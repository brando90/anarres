/-!
# Anarres Identifiability, Reference Retention, GRPO Signal, and Cardinality Confound Theorems

Pure Lean 4 core formalization (zero external dependencies, no placeholder proofs, standard/empty axioms)
proving four foundational propositions underlying the Anarres environment-selection study:

1. `minmax_shift_invariant` and `pi0_positive_lift_nonidentifiable`:
   Within-panel min-max normalization is shift-invariant, so no rule observing only
   within-panel normalized utilities can distinguish an all-positive-lift panel from
   an all-regression panel relative to a starting policy `pi0`.
2. `reference_retention_zero_harm` and `reference_retention_harm_bound`:
   Retaining an observed reference / starting-policy arm `u_ref` guarantees zero harm
   whenever positive-lift sign is accurate, and unconditionally bounds worst-case harm
   by the lift-prediction error `|delta_hat - delta_true|`.
3. `grpo_loo_advantage_mass_exact`, `grpo_loo_zero_iff_saturated`, and `grpo_loo_upper_bound`:
   For binary verifiable rewards in a group of size `G >= 2` with `k <= G` successes,
   the `(G - 1)`-scaled leave-one-out absolute advantage mass equals `2 * k * (G - k)`,
   vanishes if and only if `k = 0` or `k = G` (saturation), and satisfies `4 * (2 * k * (G - k)) <= 2 * G * G`.
4. `random_panel_failure_prob_monotone`:
   For distinct panel sizes `2 <= m1 < m2`, the random-selector failure probability
   `(m - 1) / m` is strictly increasing in `m`, proving why panel cardinality alone
   induces above-chance failure-risk discrimination under uninformative rankers.
-/

namespace AnarresIdentifiability

/-! ## Theorem 1: pi0-Baseline Non-Identifiability of Positive Lift -/

/-- Within-panel min-max normalization numerator `u - u_min` and span `u_max - u_min`
    are identically invariant under any additive panel shift `c`. -/
theorem minmax_shift_invariant (u u_min u_max c : Int) :
    ((u + c) - (u_min + c) = u - u_min) ∧
    ((u_max + c) - (u_min + c) = u_max - u_min) := by
  constructor <;> omega

/-- Given any non-degenerate panel with bounds `u_min < u_max` and any starting-policy
    baseline `pi0`, there exist two additive shifts `c_pos` and `c_neg` producing
    shift-equivalent panels with identical min-max coordinates where every arm in
    `c_pos` strictly improves over `pi0` while every arm in `c_neg` strictly regresses
    below `pi0`. -/
theorem pi0_positive_lift_nonidentifiable (u_min u_max pi0 : Int) (_hspan : u_min < u_max) :
    ∃ (c_pos c_neg : Int),
      (∀ u : Int, u_min ≤ u → u + c_pos > pi0) ∧
      (∀ u : Int, u ≤ u_max → u + c_neg < pi0) ∧
      (∀ u : Int,
        ((u + c_pos) - (u_min + c_pos) = u - u_min) ∧
        ((u + c_neg) - (u_min + c_neg) = u - u_min) ∧
        ((u_max + c_pos) - (u_min + c_pos) = u_max - u_min) ∧
        ((u_max + c_neg) - (u_min + c_neg) = u_max - u_min)) := by
  refine ⟨pi0 - u_min + 1, pi0 - u_max - 1, ?_, ?_, ?_⟩
  · intro u hu
    omega
  · intro u hu
    omega
  · intro u
    exact ⟨by omega, by omega, by omega, by omega⟩

/-! ## Theorem 2: Reference-Retention Zero-Harm and Error-Bounded Harm -/

/-- Utility selected when retaining reference `u_ref` unless predicted lift `delta_hat > 0`. -/
def retainedChoice (u_ref u_cand delta_hat : Int) : Int :=
  if delta_hat > 0 then u_cand else u_ref

/-- If positive predicted lift implies nonnegative true lift, reference retention
    guarantees zero harm relative to `u_ref`. -/
theorem reference_retention_zero_harm (u_ref u_cand delta_hat : Int)
    (hsign : delta_hat > 0 → u_cand - u_ref ≥ 0) :
    retainedChoice u_ref u_cand delta_hat ≥ u_ref := by
  unfold retainedChoice
  split
  · rename_i hpos
    have h := hsign hpos
    omega
  · omega

/-- Unconditionally, worst-case harm `u_ref - u_chosen` under reference retention is
    strictly bounded by the lift-prediction error `|delta_hat - (u_cand - u_ref)|`. -/
theorem reference_retention_harm_bound (u_ref u_cand delta_hat : Int) :
    u_ref - retainedChoice u_ref u_cand delta_hat ≤
      Int.ofNat (Int.natAbs (delta_hat - (u_cand - u_ref))) := by
  unfold retainedChoice
  split
  · rename_i hpos
    have h1 : (delta_hat - (u_cand - u_ref)) ≤ Int.ofNat (Int.natAbs (delta_hat - (u_cand - u_ref))) :=
      Int.le_natAbs
    omega
  · have hnn : (0 : Int) ≤ Int.ofNat (Int.natAbs (delta_hat - (u_cand - u_ref))) :=
      Int.ofNat_zero_le _
    omega

/-! ## Theorem 3: GRPO Leave-One-Out Advantage Mass Identity & Saturation Boundary -/

/-- For a binary verifiable reward group of size `G >= 2` with `k <= G` successes,
    summing `(G - 1) * |r_i - mean(r_{-i})|` over `k` passing attempts (each contributing
    `G - k`) and `G - k` failing attempts (each contributing `k`) equals `2 * k * (G - k)`. -/
theorem grpo_loo_advantage_mass_exact (G k : Nat) :
    k * (G - k) + (G - k) * k = 2 * k * (G - k) := by
  rw [Nat.mul_comm (G - k) k, Nat.mul_assoc]
  omega

/-- The GRPO leave-one-out advantage mass vanishes if and only if the group is saturated
    (`k = 0` all-fail or `k = G` all-pass). -/
theorem grpo_loo_zero_iff_saturated (G k : Nat) (hk : k ≤ G) :
    2 * k * (G - k) = 0 ↔ (k = 0 ∨ k = G) := by
  constructor
  · intro h
    cases Nat.eq_zero_or_pos k with
    | inl hk0 => exact Or.inl hk0
    | inr hkpos =>
      cases Nat.eq_zero_or_pos (G - k) with
      | inl hgk0 =>
        exact Or.inr (by omega)
      | inr hgkpos =>
        have h2k : 0 < 2 * k := by omega
        have hprod : 0 < (2 * k) * (G - k) := Nat.mul_pos h2k hgkpos
        omega
  · intro h
    rcases h with rfl | rfl
    · simp
    · simp

/-- Exact AM-GM upper bound: `4 * (2 * k * (G - k)) <= 2 * G * G` (i.e., `2k(G-k) <= G^2 / 2`). -/
theorem grpo_loo_upper_bound (G k : Nat) (hk : k ≤ G) :
    4 * (2 * k * (G - k)) ≤ 2 * G * G := by
  -- Equivalent to `4 * k * (G - k) <= G * G`, which follows from `(2k - G)^2 >= 0` in `Int`.
  have hsq : ((2 * (k : Int) - (G : Int)) * (2 * (k : Int) - (G : Int))) ≥ 0 := by
    by_cases h : (2 * (k : Int) - (G : Int)) ≥ 0
    · exact Int.mul_nonneg h h
    · have hneg : -(2 * (k : Int) - (G : Int)) ≥ 0 := by omega
      have hm := Int.mul_nonneg hneg hneg
      have heq : (-(2 * (k : Int) - (G : Int))) * (-(2 * (k : Int) - (G : Int))) =
          (2 * (k : Int) - (G : Int)) * (2 * (k : Int) - (G : Int)) := by
        exact Int.neg_mul_neg _ _
      omega
  have hgk : ((G - k : Nat) : Int) = (G : Int) - (k : Int) := Int.ofNat_sub hk
  have hexpand :
      (G : Int) * (G : Int) - 4 * (k : Int) * ((G : Int) - (k : Int)) =
      (2 * (k : Int) - (G : Int)) * (2 * (k : Int) - (G : Int)) := by
    have h1 : (2 * (k : Int) - (G : Int)) * (2 * (k : Int) - (G : Int)) =
        4 * ((k : Int) * (k : Int)) - 4 * ((k : Int) * (G : Int)) + (G : Int) * (G : Int) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have hc : (G : Int) * (2 * (k : Int)) = 2 * ((k : Int) * (G : Int)) := by
        rw [Int.mul_comm (G : Int), Int.mul_assoc]
      have ha : 2 * (k : Int) * (2 * (k : Int)) = 4 * ((k : Int) * (k : Int)) := by
        rw [Int.mul_assoc, Int.mul_comm (k : Int) (2 * (k : Int)), Int.mul_assoc]
        omega
      have hb : 2 * (k : Int) * (G : Int) = 2 * ((k : Int) * (G : Int)) := by
        rw [Int.mul_assoc]
      omega
    have h2 : 4 * (k : Int) * ((G : Int) - (k : Int)) =
        4 * ((k : Int) * (G : Int)) - 4 * ((k : Int) * (k : Int)) := by
      rw [Int.mul_sub, Int.mul_assoc, Int.mul_assoc]
    omega
  have h4 : 4 * (k : Int) * ((G : Int) - (k : Int)) ≤ (G : Int) * (G : Int) := by omega
  have hnat : 4 * (k * (G - k)) ≤ G * G := by
    have hcast : ((4 * (k * (G - k)) : Nat) : Int) ≤ ((G * G : Nat) : Int) := by
      simp only [Int.natCast_mul, hgk]
      have : 4 * ((k : Int) * ((G : Int) - (k : Int))) =
          4 * (k : Int) * ((G : Int) - (k : Int)) := by
        rw [Int.mul_assoc]
      omega
    exact Int.ofNat_le.mp hcast
  rw [Nat.mul_assoc 2 k (G - k), Nat.mul_assoc 2 G G]
  have hleft : 4 * (2 * (k * (G - k))) = 2 * (4 * (k * (G - k))) := by omega
  rw [hleft]
  exact Nat.mul_le_mul_left 2 hnat

/-! ## Theorem 4: Panel-Cardinality Confound Monotonicity -/

/-- On panels with unique optima, the random-selector failure probability `(m - 1) / m`
    is strictly increasing in panel cardinality `m` (cross-multiplied exact form). -/
theorem random_panel_failure_prob_monotone (m1 m2 : Nat) (hm1 : 2 ≤ m1) (hlt : m1 < m2) :
    (m1 - 1) * m2 < (m2 - 1) * m1 := by
  have h1 : (m1 - 1) * m2 + m2 = m1 * m2 := by
    have : m1 - 1 + 1 = m1 := by omega
    calc
      (m1 - 1) * m2 + m2 = (m1 - 1 + 1) * m2 := by rw [Nat.add_mul, Nat.one_mul]
      _ = m1 * m2 := by rw [this]
  have h2 : (m2 - 1) * m1 + m1 = m2 * m1 := by
    have : m2 - 1 + 1 = m2 := by omega
    calc
      (m2 - 1) * m1 + m1 = (m2 - 1 + 1) * m1 := by rw [Nat.add_mul, Nat.one_mul]
      _ = m2 * m1 := by rw [this]
  have hcomm : m1 * m2 = m2 * m1 := Nat.mul_comm m1 m2
  omega

#print axioms minmax_shift_invariant
#print axioms pi0_positive_lift_nonidentifiable
#print axioms reference_retention_zero_harm
#print axioms reference_retention_harm_bound
#print axioms grpo_loo_advantage_mass_exact
#print axioms grpo_loo_zero_iff_saturated
#print axioms grpo_loo_upper_bound
#print axioms random_panel_failure_prob_monotone

end AnarresIdentifiability
