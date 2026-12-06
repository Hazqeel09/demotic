import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-!
# Split Leakage, Design Effect, Isotropic Projection, McShane-Whitney Envelopes, Ridge LOO

Lean 4 / Mathlib formalization. Attributions and honest scope:

1. `scaffold_leakage_floor`: *model*: a scaffold-memorizer attains `R_in` on a test point whose
   scaffold has a training mate and `R_ood` otherwise, and each other scaffold member is in the
   training set independently with probability `f`, so `coll_g = 1 - (1-f)^(m_g - 1)`. `R_rand` and
   `p_coll` are *defined* by this model (clause 1 is therefore a definitional identity). The
   substantive content is the comparison `p_unif ≤ p_coll` (Chebyshev's sum inequality), the Jensen
   bound `p_unif ≤ 1 - (1-f)^(m̄-1)` and the floor `f (1 - 1/m̄) ≤ p_coll`.
2. `kish_cluster_design_effect` (algebra of the defined `N_eff = G m / deff`) and
   `kish_design_effect_from_covariance` (derives `deff = 1 + (m-1) ρ` from the equicorrelated
   covariance of the mean; Kish 1965).
3. `isotropic_projection_energy`: `E‖P y‖² = σ² tr P` for a symmetric idempotent `P` and an *isotropic*
   label ensemble (`E[y_i y_j] = σ² δ_ij`), a standard quadratic-form expectation. A permutation
   (Y-scrambling) ensemble of a fixed vector is not isotropic, so the statement does not cover it.
4. `mcshane_whitney_minimax`: McShane (1934) / Whitney (1934) extensions of Lipschitz data, bracketing
   of all Lipschitz interpolants, and the minimax property (with uniqueness) of the midpoint.
5. `ridge_loo_identity`, `ridge_leverage_bounds`, `ridge_training_mse_le_loo_mse`: the leave-one-out
   residual identity derived from the ridge/OLS normal equations (no self-consistency hypothesis), and
   leverage bounds for `λ > 0`. `loo_residual_of_self_consistent_smoother` is the older conditional
   statement for an abstract smoother matrix whose LOO prediction satisfies a self-consistency
   hypothesis.
-/

namespace Formal.Stats.SplitLeakage

open Real
open scoped BigOperators Matrix

/-! ## Section 1: Scaffold-Split Memorization Leakage Floor -/

/-- *Modelling definitions*: `coll_g = 1 - (1-f)^(m_g-1)` (probability that a scaffold-mate is in the
training set when each other member is trained independently w.p. `f`), `p_coll` its size-weighted
average (a random molecule), `R_rand` the memorizer risk `(1 - p_coll) R_ood + p_coll R_in`. Clause (1)
is then an identity by definition. Substantive: Chebyshev's sum inequality `p_unif ≤ p_coll`,
Jensen `p_unif ≤ 1 - (1-f)^(m̄-1)` and the floor `f (1 - 1/m̄) ≤ p_coll` for integer sizes `m_g ≥ 1`. -/
theorem scaffold_leakage_floor {G : Type*} (s : Finset G) (hs : s.Nonempty)
    (mNat : G → ℕ) (hm : ∀ g ∈ s, 1 ≤ mNat g)
    (f R_ood R_in : ℝ) (hf0 : 0 < f) (hf1 : f < 1) :
    let m : G → ℝ := fun g => (mNat g : ℝ)
    let N : ℝ := ∑ g ∈ s, m g
    let mbar : ℝ := N / (s.card : ℝ)
    let coll : G → ℝ := fun g => 1 - (1 - f) ^ (m g - 1)
    let p_coll : ℝ := (∑ g ∈ s, m g * coll g) / N
    let p_unif : ℝ := (∑ g ∈ s, coll g) / (s.card : ℝ)
    let R_rand : ℝ := (1 - p_coll) * R_ood + p_coll * R_in
    -- (1) memorization-illusion risk reduction
    (R_ood - R_rand = p_coll * (R_ood - R_in)) ∧
    -- (2) Chebyshev size-biased dominance: p_unif ≤ p_coll
    (p_unif ≤ p_coll) ∧
    -- (3) Jensen concavity bound on cluster-average leakage: p_unif ≤ 1 - (1 - f)^(m̄ - 1)
    (p_unif ≤ 1 - (1 - f) ^ (mbar - 1)) ∧
    -- (4) redundancy lower floor: f * (1 - 1 / m̄) ≤ p_coll
    (f * (1 - 1 / mbar) ≤ p_coll) := by
  intro m N mbar coll p_coll p_unif R_rand
  have hcard_pos : (0 : ℝ) < (s.card : ℝ) := by exact_mod_cast hs.card_pos
  have hm_ge1 : ∀ g ∈ s, (1 : ℝ) ≤ m g := fun g hg => by unfold m; exact_mod_cast hm g hg
  have hN_pos : 0 < N := by
    unfold N
    exact Finset.sum_pos (fun g hg => lt_of_lt_of_le one_pos (hm_ge1 g hg)) hs
  have hr_pos : 0 < 1 - f := by linarith
  have hr_lt1 : 1 - f < 1 := by linarith
  have hlogr_neg : Real.log (1 - f) < 0 := Real.log_neg hr_pos hr_lt1
  have hcoll_mono : ∀ g₁ g₂, m g₁ ≤ m g₂ → coll g₁ ≤ coll g₂ := by
    intro g₁ g₂ hle
    unfold coll
    have hexp : (1 - f) ^ (m g₂ - 1) ≤ (1 - f) ^ (m g₁ - 1) := by
      rw [Real.rpow_def_of_pos hr_pos, Real.rpow_def_of_pos hr_pos]
      exact exp_le_exp.mpr (mul_le_mul_of_nonpos_left (by linarith) (le_of_lt hlogr_neg))
    linarith
  have hcheb : p_unif ≤ p_coll := by
    unfold p_unif p_coll
    rw [div_le_div_iff₀ hcard_pos hN_pos]
    have hpair_nn : 0 ≤ ∑ g₁ ∈ s, ∑ g₂ ∈ s, (m g₁ - m g₂) * (coll g₁ - coll g₂) := by
      refine Finset.sum_nonneg (fun g₁ _ => Finset.sum_nonneg (fun g₂ _ => ?_))
      rcases le_total (m g₁) (m g₂) with h | h
      · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [hcoll_mono g₁ g₂ h])
      · exact mul_nonneg (by linarith) (by linarith [hcoll_mono g₂ g₁ h])
    have hexpand : ∑ g₁ ∈ s, ∑ g₂ ∈ s, (m g₁ - m g₂) * (coll g₁ - coll g₂) =
        2 * ((s.card : ℝ) * (∑ g ∈ s, m g * coll g) - N * (∑ g ∈ s, coll g)) := by
      have h1 : ∀ g₁ g₂, (m g₁ - m g₂) * (coll g₁ - coll g₂) =
          m g₁ * coll g₁ + m g₂ * coll g₂ - m g₁ * coll g₂ - m g₂ * coll g₁ := fun _ _ => by ring
      calc ∑ g₁ ∈ s, ∑ g₂ ∈ s, (m g₁ - m g₂) * (coll g₁ - coll g₂)
          = ∑ g₁ ∈ s, ∑ g₂ ∈ s, (m g₁ * coll g₁ + m g₂ * coll g₂ - m g₁ * coll g₂ - m g₂ * coll g₁) :=
              Finset.sum_congr rfl (fun g₁ _ => Finset.sum_congr rfl (fun g₂ _ => h1 g₁ g₂))
        _ = (∑ g₁ ∈ s, ∑ _g₂ ∈ s, m g₁ * coll g₁) + (∑ _g₁ ∈ s, ∑ g₂ ∈ s, m g₂ * coll g₂) -
            (∑ g₁ ∈ s, ∑ g₂ ∈ s, m g₁ * coll g₂) - (∑ g₁ ∈ s, ∑ g₂ ∈ s, m g₂ * coll g₁) := by
              simp_rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
        _ = 2 * ((s.card : ℝ) * (∑ g ∈ s, m g * coll g) - N * (∑ g ∈ s, coll g)) := by
              have ha : ∑ g₁ ∈ s, ∑ _g₂ ∈ s, m g₁ * coll g₁ = (s.card : ℝ) * (∑ g ∈ s, m g * coll g) := by
                simp_rw [Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
              have hb : ∑ _g₁ ∈ s, ∑ g₂ ∈ s, m g₂ * coll g₂ = (s.card : ℝ) * (∑ g ∈ s, m g * coll g) := by
                rw [Finset.sum_const, nsmul_eq_mul]
              have hc : ∑ g₁ ∈ s, ∑ g₂ ∈ s, m g₁ * coll g₂ = N * (∑ g ∈ s, coll g) := by
                unfold N; rw [Finset.sum_mul]
                exact Finset.sum_congr rfl (fun g₁ _ => (Finset.mul_sum _ _ _).symm)
              have hd : ∑ g₁ ∈ s, ∑ g₂ ∈ s, m g₂ * coll g₁ = N * (∑ g ∈ s, coll g) := by
                rw [Finset.sum_comm]; exact hc
              rw [ha, hb, hc, hd]; ring
    linarith [hpair_nn, hexpand]
  have hjensen : p_unif ≤ 1 - (1 - f) ^ (mbar - 1) := by
    have hpt : ∀ g ∈ s, (1 - f) ^ (mbar - 1) * (1 + Real.log (1 - f) * (m g - mbar)) ≤
        (1 - f) ^ (m g - 1) := by
      intro g _
      rw [Real.rpow_def_of_pos hr_pos, Real.rpow_def_of_pos hr_pos]
      have hdiff : Real.log (1 - f) * (m g - 1) =
          Real.log (1 - f) * (mbar - 1) + Real.log (1 - f) * (m g - mbar) := by ring
      rw [hdiff, exp_add]
      have hlin := add_one_le_exp (Real.log (1 - f) * (m g - mbar))
      have hexp_pos : 0 < exp (Real.log (1 - f) * (mbar - 1)) := exp_pos _
      nlinarith
    have hzero : ∑ g ∈ s, (m g - mbar) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
      unfold mbar N
      field_simp [ne_of_gt hcard_pos]
      ring
    have hsum_ge : (s.card : ℝ) * (1 - f) ^ (mbar - 1) ≤ ∑ g ∈ s, (1 - f) ^ (m g - 1) := by
      have h1 := Finset.sum_le_sum hpt
      have hlhs : ∑ g ∈ s, (1 - f) ^ (mbar - 1) * (1 + Real.log (1 - f) * (m g - mbar)) =
          (s.card : ℝ) * (1 - f) ^ (mbar - 1) := by
        calc ∑ g ∈ s, (1 - f) ^ (mbar - 1) * (1 + Real.log (1 - f) * (m g - mbar))
            = (∑ _g ∈ s, (1 - f) ^ (mbar - 1)) +
              (1 - f) ^ (mbar - 1) * Real.log (1 - f) * (∑ g ∈ s, (m g - mbar)) := by
                rw [Finset.mul_sum, ← Finset.sum_add_distrib]
                refine Finset.sum_congr rfl (fun g _ => by ring)
          _ = (s.card : ℝ) * (1 - f) ^ (mbar - 1) := by
                rw [hzero, mul_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      linarith
    have havg : (1 - f) ^ (mbar - 1) ≤ (∑ g ∈ s, (1 - f) ^ (m g - 1)) / (s.card : ℝ) :=
      (le_div_iff₀' hcard_pos).mpr hsum_ge
    unfold p_unif coll
    have hrew : (∑ g ∈ s, (1 - (1 - f) ^ (m g - 1))) / (s.card : ℝ) =
        1 - (∑ g ∈ s, (1 - f) ^ (m g - 1)) / (s.card : ℝ) := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one, sub_div,
        div_self (ne_of_gt hcard_pos)]
    linarith
  -- (4) Redundancy floor: for every integer m_g ≥ 1, m_g * coll_g ≥ f * (m_g - 1)
  have hfloor : f * (1 - 1 / mbar) ≤ p_coll := by
    have hpt_lb : ∀ g ∈ s, f * (m g - 1) ≤ m g * coll g := by
      intro g hg
      by_cases hm1 : mNat g = 1
      · have hmg : m g = 1 := by unfold m; rw [hm1]; simp
        rw [hmg]; unfold coll; rw [hmg]; simp
      · have hm2 : 2 ≤ mNat g := by have := hm g hg; omega
        have hmg2 : (2 : ℝ) ≤ m g := by unfold m; exact_mod_cast hm2
        have hpow_le : (1 - f) ^ (m g - 1) ≤ 1 - f := by
          rw [Real.rpow_def_of_pos hr_pos]
          have h1 : Real.log (1 - f) * (m g - 1) ≤ Real.log (1 - f) * 1 :=
            mul_le_mul_of_nonpos_left (by linarith) (le_of_lt hlogr_neg)
          calc exp (Real.log (1 - f) * (m g - 1)) ≤ exp (Real.log (1 - f) * 1) := exp_le_exp.mpr h1
            _ = 1 - f := by rw [mul_one, exp_log hr_pos]
        have hcoll_ge : f ≤ coll g := by unfold coll; linarith
        nlinarith [hmg2, hf0]
    have hsum_lb : f * (N - (s.card : ℝ)) ≤ ∑ g ∈ s, m g * coll g := by
      calc f * (N - (s.card : ℝ))
          = ∑ g ∈ s, f * (m g - 1) := by
              unfold N
              rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one]
        _ ≤ ∑ g ∈ s, m g * coll g := Finset.sum_le_sum hpt_lb
    have hmbar_rew : f * (1 - 1 / mbar) = f * (N - (s.card : ℝ)) / N := by
      unfold mbar
      field_simp [ne_of_gt hN_pos, ne_of_gt hcard_pos]
    rw [hmbar_rew]
    unfold p_coll
    exact div_le_div_of_nonneg_right hsum_lb (le_of_lt hN_pos)
  exact ⟨by unfold R_rand; ring, hcheb, hjensen, hfloor⟩

/-! ## Section 2: Kish Intra-Cluster Variance Inflation & Effective Sample Size -/

/-- Algebra of the *defined* quantities `deff = 1 + (m-1)ρ`, `N_eff = G m / deff`: `1 ≤ deff ≤ m` for
`ρ ∈ [0,1]`, `G ≤ N_eff ≤ G m`, `N_eff = G` at `ρ = 1`. The definition of `deff` is justified by
`kish_design_effect_from_covariance`. -/
theorem kish_cluster_design_effect (G m : ℕ) (σsq ρ : ℝ)
    (hG : 0 < G) (hm : 0 < m) (hσ : 0 < σsq) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    let deff := 1 + ((m : ℝ) - 1) * ρ
    let varMean := (σsq / ((G : ℝ) * (m : ℝ))) * deff
    let nEff := ((G : ℝ) * (m : ℝ)) / deff
    -- (1) design effect bounds: 1 ≤ deff ≤ m
    (1 ≤ deff ∧ deff ≤ (m : ℝ)) ∧
    -- (2) effective sample size identity: varMean = σ² / N_eff
    (varMean = σsq / nEff) ∧
    -- (3) effective sample size collapse sandwich: G ≤ N_eff ≤ G * m, equal to G at ρ = 1
    ((G : ℝ) ≤ nEff ∧ nEff ≤ (G : ℝ) * (m : ℝ) ∧ (ρ = 1 → nEff = (G : ℝ))) := by
  intro deff varMean nEff
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast hG
  have hm_ge1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hm_pos : (0 : ℝ) < (m : ℝ) := by linarith
  have hdeff_ge1 : 1 ≤ deff := by unfold deff; nlinarith
  have hdeff_le_m : deff ≤ (m : ℝ) := by unfold deff; nlinarith
  have hdeff_pos : 0 < deff := by linarith
  refine ⟨⟨hdeff_ge1, hdeff_le_m⟩, ?_, ?_, ?_, ?_⟩
  · unfold varMean nEff
    field_simp [ne_of_gt hG_pos, ne_of_gt hm_pos, ne_of_gt hdeff_pos]
  · unfold nEff
    rw [le_div_iff₀ hdeff_pos]
    nlinarith [hG_pos, hdeff_le_m]
  · unfold nEff
    rw [div_le_iff₀ hdeff_pos]
    nlinarith [mul_pos hG_pos hm_pos, hdeff_ge1]
  · intro h1
    unfold nEff deff
    rw [h1, mul_one]
    have hsimp : 1 + ((m : ℝ) - 1) = (m : ℝ) := by ring
    rw [hsimp, mul_div_cancel_right₀ _ (ne_of_gt hm_pos)]

/-- Equicorrelated cluster covariance on `G` clusters of `m` observations: variance `σ²`, correlation
`ρ` inside a cluster, `0` across clusters. -/
def clusterCov (σsq ρ : ℝ) {G m : ℕ} (a b : Fin G × Fin m) : ℝ :=
  if a = b then σsq else if a.1 = b.1 then ρ * σsq else 0

/-- Derivation of the design effect from the covariance structure: the variance of the mean of the
`G m` observations with covariance `clusterCov` is `(σ²/(G m)) (1 + (m-1) ρ)`, so the effective
sample size `σ² / Var(mean)` equals `G m / (1 + (m-1) ρ)` (Kish 1965, §5.4). -/
theorem kish_design_effect_from_covariance (G m : ℕ) (σsq ρ : ℝ)
    (hG : 0 < G) (hm : 0 < m) (hσ : 0 < σsq) (hρ0 : 0 ≤ ρ) :
    let varMean := (∑ a : Fin G × Fin m, ∑ b : Fin G × Fin m, clusterCov σsq ρ a b) /
      ((G : ℝ) * (m : ℝ)) ^ 2
    varMean = (σsq / ((G : ℝ) * (m : ℝ))) * (1 + ((m : ℝ) - 1) * ρ) ∧
    σsq / varMean = ((G : ℝ) * (m : ℝ)) / (1 + ((m : ℝ) - 1) * ρ) := by
  intro varMean
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast hG
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hdeff : 0 < 1 + ((m : ℝ) - 1) * ρ := by nlinarith
  have hrow : ∀ a : Fin G × Fin m,
      ∑ b : Fin G × Fin m, clusterCov σsq ρ a b = σsq * (1 + ((m : ℝ) - 1) * ρ) := by
    intro a
    have hterm : ∀ b : Fin G × Fin m, clusterCov σsq ρ a b =
        ρ * σsq * (if a.1 = b.1 then 1 else 0) + (1 - ρ) * σsq * (if a = b then 1 else 0) := by
      intro b
      unfold clusterCov
      by_cases h1 : a = b
      · subst h1; simp; ring
      · by_cases h2 : a.1 = b.1 <;> simp [h1, h2]
    simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hc1 : ∑ b : Fin G × Fin m, (if a.1 = b.1 then (1 : ℝ) else 0) = (m : ℝ) := by
      rw [Fintype.sum_prod_type]
      have hg : ∀ g' : Fin G, ∑ k' : Fin m, (if a.1 = (g', k').1 then (1 : ℝ) else 0) =
          if a.1 = g' then (m : ℝ) else 0 := by
        intro g'
        by_cases h : a.1 = g' <;> simp [h]
      simp_rw [hg]
      simp
    have hc2 : ∑ b : Fin G × Fin m, (if a = b then (1 : ℝ) else 0) = 1 := by
      simp
    rw [hc1, hc2]
    ring
  have htot : ∑ a : Fin G × Fin m, ∑ b : Fin G × Fin m, clusterCov σsq ρ a b =
      (G : ℝ) * (m : ℝ) * (σsq * (1 + ((m : ℝ) - 1) * ρ)) := by
    rw [Finset.sum_congr rfl (fun a _ => hrow a)]
    simp [Finset.sum_const, Finset.card_univ]
  have h1 : varMean = (σsq / ((G : ℝ) * (m : ℝ))) * (1 + ((m : ℝ) - 1) * ρ) := by
    unfold varMean
    rw [htot]
    field_simp
  refine ⟨h1, ?_⟩
  rw [h1]
  field_simp

/-! ## Section 3: Isotropic Projection Energy -/

/-- Expected squared norm of a projected random label vector. For a symmetric idempotent `P` and a finite
ensemble with `E[y_i y_j] = σ² δ_ij` (hypothesis `hiso`: isotropy), `E‖P y‖² = σ² tr P`, `E‖y‖² = σ² n`, so
the *ratio of expectations* is `tr P / n`. This is not `E[R²]` (a ratio inside the expectation) and not a
Y-randomization (permutation) null: permutation ensembles are not isotropic. -/
theorem isotropic_projection_energy {Ω : Type*} (s : Finset Ω) {n : ℕ} (hn : 0 < n)
    (w : Ω → ℝ) (y : Ω → Fin n → ℝ) (P : Fin n → Fin n → ℝ) (σsq : ℝ) (hσ : 0 < σsq)
    (hsym : ∀ i j, P i j = P j i)
    (hidem : ∀ i j, ∑ k : Fin n, P i k * P k j = P i j)
    (hiso : ∀ i j, ∑ ω ∈ s, w ω * y ω i * y ω j = if i = j then σsq else 0) :
    let trP : ℝ := ∑ i : Fin n, P i i
    let expPySq : ℝ := ∑ ω ∈ s, w ω * ∑ i : Fin n, (∑ j : Fin n, P i j * y ω j) ^ 2
    let expYSq : ℝ := ∑ ω ∈ s, w ω * ∑ i : Fin n, (y ω i) ^ 2
    (expPySq = σsq * trP) ∧
    (expYSq = σsq * (n : ℝ)) ∧
    (expPySq / expYSq = trP / (n : ℝ)) := by
  intro trP expPySq expYSq
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hY : expYSq = σsq * (n : ℝ) := by
    unfold expYSq
    calc ∑ ω ∈ s, w ω * ∑ i : Fin n, (y ω i) ^ 2
        = ∑ i : Fin n, ∑ ω ∈ s, w ω * y ω i * y ω i := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun ω _ => by ring))
      _ = ∑ _i : Fin n, σsq := Finset.sum_congr rfl (fun i _ => by simpa using hiso i i)
      _ = σsq * (n : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  have hPy : expPySq = σsq * trP := by
    unfold expPySq
    -- Expand ∑_ω w_ω ∑_i (∑_j P_ij y_ωj)² = ∑_{i,j,k} P_ij P_ik (∑_ω w_ω y_ωj y_ωk)
    have hstep1 : ∑ ω ∈ s, w ω * ∑ i : Fin n, (∑ j : Fin n, P i j * y ω j) ^ 2 =
        ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (∑ ω ∈ s, w ω * y ω j * y ω k) := by
      have hexp : ∀ ω, w ω * ∑ i : Fin n, (∑ j : Fin n, P i j * y ω j) ^ 2 =
          ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (w ω * y ω j * y ω k) := by
        intro ω
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [sq, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun k _ => by ring)
      calc ∑ ω ∈ s, w ω * ∑ i : Fin n, (∑ j : Fin n, P i j * y ω j) ^ 2
          = ∑ ω ∈ s, ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (w ω * y ω j * y ω k) :=
              Finset.sum_congr rfl (fun ω _ => hexp ω)
        _ = ∑ i : Fin n, ∑ ω ∈ s, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (w ω * y ω j * y ω k) :=
              Finset.sum_comm
        _ = ∑ i : Fin n, ∑ j : Fin n, ∑ ω ∈ s, ∑ k : Fin n, P i j * P i k * (w ω * y ω j * y ω k) :=
              Finset.sum_congr rfl (fun i _ => Finset.sum_comm)
        _ = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, ∑ ω ∈ s, P i j * P i k * (w ω * y ω j * y ω k) :=
              Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => Finset.sum_comm))
        _ = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (∑ ω ∈ s, w ω * y ω j * y ω k) :=
              Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ =>
                Finset.sum_congr rfl (fun k _ => (Finset.mul_sum _ _ _).symm)))
    rw [hstep1]
    have hstep2 : ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, P i j * P i k * (∑ ω ∈ s, w ω * y ω j * y ω k) =
        ∑ i : Fin n, σsq * (∑ j : Fin n, P i j * P j i) := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hinner : ∀ j : Fin n, ∑ k : Fin n, P i j * P i k * (∑ ω ∈ s, w ω * y ω j * y ω k) =
          σsq * (P i j * P j i) := by
        intro j
        have hsub : ∀ k : Fin n, P i j * P i k * (∑ ω ∈ s, w ω * y ω j * y ω k) =
            if j = k then σsq * (P i j * P j i) else 0 := by
          intro k
          rw [hiso j k]
          split_ifs with hjk
          · subst hjk; rw [hsym i j]; ring
          · ring
        rw [Finset.sum_congr rfl (fun k _ => hsub k)]
        simp [Finset.sum_ite_eq]
      rw [Finset.sum_congr rfl (fun j _ => hinner j), ← Finset.mul_sum]
    rw [hstep2, ← Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl (fun i _ => hidem i i)
  refine ⟨hPy, hY, ?_⟩
  rw [hPy, hY]
  field_simp [ne_of_gt hσ, ne_of_gt hn_pos]

/-! ## Section 4: McShane–Whitney Applicability-Domain Minimax Lipschitz Envelope -/

/-- McShane (1934) / Whitney (1934) envelopes `f_-(z) = max_i (y_i - L d(z, x_i))`, `f_+(z) = min_i (y_i + L d(z, x_i))`
for `L`-consistent data on a pseudometric space: both are `L`-Lipschitz interpolants, every `L`-Lipschitz
interpolant lies between them, the midpoint has worst-case error `(f_+ - f_-)/2 ≤ L min_i d(z, x_i)`, no
prediction does better, and the midpoint is the unique minimizer. -/
theorem mcshane_whitney_minimax {X : Type*} [PseudoMetricSpace X] {n : ℕ} (hn : 0 < n)
    (x : Fin n → X) (y : Fin n → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (hcons : ∀ i j : Fin n, |y i - y j| ≤ L * dist (x i) (x j)) :
    haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
    let fLo : X → ℝ := fun z => Finset.univ.sup' Finset.univ_nonempty (fun i => y i - L * dist z (x i))
    let fHi : X → ℝ := fun z => Finset.univ.inf' Finset.univ_nonempty (fun i => y i + L * dist z (x i))
    let fMid : X → ℝ := fun z => (fLo z + fHi z) / 2
    -- (1) bracketing: f_-(z) ≤ f_+(z) and every L-Lipschitz interpolant lies in [f_-(z), f_+(z)]
    (∀ z : X, fLo z ≤ fHi z) ∧
    (∀ (f : X → ℝ), (∀ i : Fin n, f (x i) = y i) → (∀ u v : X, |f u - f v| ≤ L * dist u v) →
      ∀ z : X, fLo z ≤ f z ∧ f z ≤ fHi z) ∧
    -- (2) attainment: BOTH f_- and f_+ interpolate all training points and are L-Lipschitz
    ((∀ i : Fin n, fLo (x i) = y i ∧ fHi (x i) = y i) ∧
     (∀ u v : X, |fLo u - fLo v| ≤ L * dist u v ∧ |fHi u - fHi v| ≤ L * dist u v)) ∧
    -- (3) Minimax optimality of midpoint f̂(z): worst-case error = (f_+ - f_-)/2 ≤ L * min_i d(z, x_i),
    --     and NO scalar prediction ŷ can beat (f_+ - f_-)/2 against {f_-, f_+}
    (∀ z : X,
      (∀ i : Fin n, (fHi z - fLo z) / 2 ≤ L * dist z (x i)) ∧
      (|fMid z - fLo z| = (fHi z - fLo z) / 2 ∧ |fMid z - fHi z| = (fHi z - fLo z) / 2) ∧
      (∀ yhat : ℝ, (fHi z - fLo z) / 2 ≤ max (|yhat - fLo z|) (|yhat - fHi z|)) ∧
      -- uniqueness of the minimax prediction
      (∀ yhat : ℝ, max (|yhat - fLo z|) (|yhat - fHi z|) ≤ (fHi z - fLo z) / 2 → yhat = fMid z) ∧
      -- the worst case over ALL L-Lipschitz interpolants is attained by the two envelopes
      (∀ (yhat : ℝ) (f : X → ℝ), (∀ i : Fin n, f (x i) = y i) →
        (∀ u v : X, |f u - f v| ≤ L * dist u v) →
        |yhat - f z| ≤ max (|yhat - fLo z|) (|yhat - fHi z|))) := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  intro fLo fHi fMid
  have hlo_le_hi : ∀ z : X, fLo z ≤ fHi z := by
    intro z
    unfold fLo fHi
    rw [Finset.sup'_le_iff]
    intro i _
    rw [Finset.le_inf'_iff]
    intro j _
    have htri : dist (x i) (x j) ≤ dist z (x i) + dist z (x j) := by
      rw [dist_comm z (x i)]; exact dist_triangle (x i) z (x j)
    have hdiff : y i - y j ≤ L * dist (x i) (x j) := le_trans (le_abs_self _) (hcons i j)
    nlinarith [mul_le_mul_of_nonneg_left htri hL]
  have hbracket : ∀ (f : X → ℝ), (∀ i : Fin n, f (x i) = y i) →
      (∀ u v : X, |f u - f v| ≤ L * dist u v) → ∀ z : X, fLo z ≤ f z ∧ f z ≤ fHi z := by
    intro f hinterp hlip z
    constructor
    · unfold fLo; rw [Finset.sup'_le_iff]; intro i _
      have h1 := hlip (x i) z
      rw [hinterp i, dist_comm] at h1
      have h2 := le_trans (le_abs_self _) h1
      linarith
    · unfold fHi; rw [Finset.le_inf'_iff]; intro i _
      have h1 := hlip z (x i)
      rw [hinterp i] at h1
      have h2 := le_trans (le_abs_self _) h1
      linarith
  have hinterp_env : ∀ i : Fin n, fLo (x i) = y i ∧ fHi (x i) = y i := by
    intro i
    have hlo_ge : y i ≤ fLo (x i) := by
      unfold fLo
      have h1 := Finset.le_sup' (f := fun j => y j - L * dist (x i) (x j)) (Finset.mem_univ i)
      rw [dist_self, mul_zero, sub_zero] at h1
      exact h1
    have hhi_le : fHi (x i) ≤ y i := by
      unfold fHi
      have h1 := Finset.inf'_le (f := fun j => y j + L * dist (x i) (x j)) (Finset.mem_univ i)
      rw [dist_self, mul_zero, add_zero] at h1
      exact h1
    have hmid := hlo_le_hi (x i)
    exact ⟨by linarith, by linarith⟩
  have hlip_env : ∀ u v : X, |fLo u - fLo v| ≤ L * dist u v ∧ |fHi u - fHi v| ≤ L * dist u v := by
    have hlo_one : ∀ a b : X, fLo a - fLo b ≤ L * dist a b := by
      intro a b
      have hsup : fLo a ≤ fLo b + L * dist a b := by
        unfold fLo; rw [Finset.sup'_le_iff]; intro i _
        have hbi := Finset.le_sup' (f := fun j => y j - L * dist b (x j)) (Finset.mem_univ i)
        have htri : dist b (x i) ≤ dist a b + dist a (x i) := by
          rw [dist_comm a b]; exact dist_triangle b a (x i)
        nlinarith [mul_le_mul_of_nonneg_left htri hL]
      linarith
    have hhi_one : ∀ a b : X, fHi a - fHi b ≤ L * dist a b := by
      intro a b
      have hinf : fHi a - L * dist a b ≤ fHi b := by
        unfold fHi; rw [Finset.le_inf'_iff]; intro i _
        have hai := Finset.inf'_le (f := fun j => y j + L * dist a (x j)) (Finset.mem_univ i)
        have htri : dist a (x i) ≤ dist a b + dist b (x i) := dist_triangle a b (x i)
        nlinarith [mul_le_mul_of_nonneg_left htri hL]
      linarith
    intro u v
    constructor
    · rw [abs_le]
      have h1 := hlo_one u v
      have h2 := hlo_one v u
      rw [dist_comm] at h2
      exact ⟨by linarith, h1⟩
    · rw [abs_le]
      have h1 := hhi_one u v
      have h2 := hhi_one v u
      rw [dist_comm] at h2
      exact ⟨by linarith, h1⟩
  refine ⟨hlo_le_hi, hbracket, ⟨hinterp_env, hlip_env⟩, ?_⟩
  intro z
  have hgap_nn : 0 ≤ (fHi z - fLo z) / 2 := by linarith [hlo_le_hi z]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro i
    have hlo_ge : y i - L * dist z (x i) ≤ fLo z :=
      Finset.le_sup' (f := fun j => y j - L * dist z (x j)) (Finset.mem_univ i)
    have hhi_le : fHi z ≤ y i + L * dist z (x i) :=
      Finset.inf'_le (f := fun j => y j + L * dist z (x j)) (Finset.mem_univ i)
    linarith
  · constructor
    · have h1 : fMid z - fLo z = (fHi z - fLo z) / 2 := by unfold fMid; ring
      rw [h1, abs_of_nonneg hgap_nn]
    · have h2 : fMid z - fHi z = -((fHi z - fLo z) / 2) := by unfold fMid; ring
      rw [h2, abs_neg, abs_of_nonneg hgap_nn]
  · intro yhat
    have h1 : fHi z - yhat ≤ |yhat - fHi z| := by
      have := neg_le_abs (yhat - fHi z); linarith
    have h2 : yhat - fLo z ≤ |yhat - fLo z| := le_abs_self _
    have hm1 : |yhat - fLo z| ≤ max (|yhat - fLo z|) (|yhat - fHi z|) := le_max_left _ _
    have hm2 : |yhat - fHi z| ≤ max (|yhat - fLo z|) (|yhat - fHi z|) := le_max_right _ _
    linarith
  · intro yhat hmax
    have h1 : |yhat - fLo z| ≤ (fHi z - fLo z) / 2 := le_trans (le_max_left _ _) hmax
    have h2 : |yhat - fHi z| ≤ (fHi z - fLo z) / 2 := le_trans (le_max_right _ _) hmax
    rw [abs_le] at h1 h2
    show yhat = (fLo z + fHi z) / 2
    linarith [h1.1, h1.2, h2.1, h2.2]
  · intro yhat f hint hlip
    obtain ⟨hl, hu⟩ := hbracket f hint hlip z
    rcases le_total (f z) yhat with hc | hc
    · calc |yhat - f z| = yhat - f z := abs_of_nonneg (by linarith)
        _ ≤ yhat - fLo z := by linarith
        _ ≤ |yhat - fLo z| := le_abs_self _
        _ ≤ max _ _ := le_max_left _ _
    · calc |yhat - f z| = f z - yhat := by rw [abs_of_nonpos (by linarith)]; ring
        _ ≤ fHi z - yhat := by linarith
        _ ≤ |yhat - fHi z| := by have := neg_le_abs (yhat - fHi z); linarith
        _ ≤ max _ _ := le_max_right _ _

/-! ## Section 5: Leave-One-Out (LOO) Leverage Identity -/

/-- *Conditional* statement (kept for comparison with `ridge_loo_identity`): the hypothesis `hself` says
the LOO prediction is self-consistent for the smoother matrix `H`; it is not derived from a fit.
Given it:
when `ỹ_i = ∑_{j ≠ i} H_ij y_j + H_ii ỹ_i` with `H_ii < 1`, then `y_i - ỹ_i = (y_i - ŷ_i) / (1 - H_ii)`,
and in-sample training MSE never exceeds LOO-CV MSE whenever `0 ≤ H_ii < 1`. -/
theorem loo_residual_of_self_consistent_smoother {n : ℕ} (H : Fin n → Fin n → ℝ) (y yloo : Fin n → ℝ)
    (hH_lt1 : ∀ i : Fin n, H i i < 1)
    (hself : ∀ i : Fin n,
      yloo i = (∑ j ∈ Finset.univ.erase i, H i j * y j) + H i i * yloo i) :
    let yhat : Fin n → ℝ := fun i => ∑ j : Fin n, H i j * y j
    -- (1) pointwise LOO residual inflation formula
    (∀ i : Fin n, y i - yloo i = (y i - yhat i) / (1 - H i i)) ∧
    -- (2) training vs. LOO-CV MSE optimism inequality whenever 0 ≤ H_ii < 1
    ((∀ i : Fin n, 0 ≤ H i i) →
      ∑ i : Fin n, (y i - yhat i) ^ 2 ≤ ∑ i : Fin n, (y i - yloo i) ^ 2) := by
  intro yhat
  have hpt : ∀ i : Fin n, y i - yloo i = (y i - yhat i) / (1 - H i i) := by
    intro i
    have hsplit : yhat i = H i i * y i + ∑ j ∈ Finset.univ.erase i, H i j * y j := by
      unfold yhat
      exact (Finset.add_sum_erase Finset.univ (fun j => H i j * y j) (Finset.mem_univ i)).symm
    have hdiff : (1 - H i i) * (y i - yloo i) = y i - yhat i := by
      have hs := hself i
      linarith [hsplit, hs]
    have hden : 0 < 1 - H i i := by linarith [hH_lt1 i]
    exact eq_div_of_mul_eq (ne_of_gt hden) (by linarith)
  refine ⟨hpt, ?_⟩
  intro hH_nn
  refine Finset.sum_le_sum (fun i _ => ?_)
  rw [hpt i, div_pow]
  have h1 : 0 < 1 - H i i := by linarith [hH_lt1 i]
  have h2 : 1 - H i i ≤ 1 := by linarith [hH_nn i]
  have hsq_pos : 0 < (1 - H i i) ^ 2 := sq_pos_of_pos h1
  have hsq_le1 : (1 - H i i) ^ 2 ≤ 1 := by nlinarith
  rw [le_div_iff₀ hsq_pos]
  nlinarith [sq_nonneg (y i - yhat i)]

/-! ## Section 6: LOO identity derived from the ridge / OLS normal equations -/

/-- Regularized Gram matrix `λ I + ∑_{j ∈ s} x_j x_jᵀ` of the observations in `s` (rows `x_j`). -/
def ridgeGram {n p : ℕ} (x : Fin n → Fin p → ℝ) (lam : ℝ) (s : Finset (Fin n)) :
    Matrix (Fin p) (Fin p) ℝ :=
  Matrix.of fun a b => (if a = b then lam else 0) + ∑ j ∈ s, x j a * x j b

/-- Right-hand side `∑_{j ∈ s} y_j x_j` of the ridge normal equations. -/
def ridgeRhs {n p : ℕ} (x : Fin n → Fin p → ℝ) (y : Fin n → ℝ) (s : Finset (Fin n)) :
    Fin p → ℝ :=
  fun a => ∑ j ∈ s, y j * x j a

lemma ridgeGram_mulVec_apply {n p : ℕ} (x : Fin n → Fin p → ℝ) (lam : ℝ) (s : Finset (Fin n))
    (v : Fin p → ℝ) (a : Fin p) :
    (ridgeGram x lam s *ᵥ v) a = lam * v a + ∑ j ∈ s, x j a * (x j ⬝ᵥ v) := by
  simp only [Matrix.mulVec, dotProduct, ridgeGram, Matrix.of_apply, add_mul,
    Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  congr 1
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun b _ => by ring))

lemma ridgeGram_quad {n p : ℕ} (x : Fin n → Fin p → ℝ) (lam : ℝ) (s : Finset (Fin n))
    (v : Fin p → ℝ) :
    v ⬝ᵥ (ridgeGram x lam s *ᵥ v) = lam * (v ⬝ᵥ v) + ∑ j ∈ s, (x j ⬝ᵥ v) ^ 2 := by
  have h : ∀ a, v a * (ridgeGram x lam s *ᵥ v) a =
      lam * (v a * v a) + ∑ j ∈ s, (x j ⬝ᵥ v) * (x j a * v a) := by
    intro a
    rw [ridgeGram_mulVec_apply, mul_add, Finset.mul_sum]
    congr 1
    · ring
    · exact Finset.sum_congr rfl (fun j _ => by ring)
  have h2 : ∀ j, ∑ a, (x j ⬝ᵥ v) * (x j a * v a) = (x j ⬝ᵥ v) ^ 2 := by
    intro j
    rw [← Finset.mul_sum]
    rw [sq]
    rfl
  calc v ⬝ᵥ (ridgeGram x lam s *ᵥ v)
      = ∑ a, v a * (ridgeGram x lam s *ᵥ v) a := rfl
    _ = ∑ a, (lam * (v a * v a) + ∑ j ∈ s, (x j ⬝ᵥ v) * (x j a * v a)) :=
        Finset.sum_congr rfl (fun a _ => h a)
    _ = lam * (v ⬝ᵥ v) + ∑ j ∈ s, ∑ a, (x j ⬝ᵥ v) * (x j a * v a) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_comm]
        rfl
    _ = lam * (v ⬝ᵥ v) + ∑ j ∈ s, (x j ⬝ᵥ v) ^ 2 := by
        rw [Finset.sum_congr rfl (fun j _ => h2 j)]

/-- For `λ > 0` the regularized Gram matrix is invertible. -/
lemma ridgeGram_det_isUnit {n p : ℕ} (x : Fin n → Fin p → ℝ) (lam : ℝ) (hlam : 0 < lam)
    (s : Finset (Fin n)) : IsUnit (ridgeGram x lam s).det := by
  rw [isUnit_iff_ne_zero]
  intro hdet
  obtain ⟨v, hv, hAv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet
  have hq := ridgeGram_quad x lam s v
  rw [hAv, dotProduct_zero] at hq
  have hnn : 0 ≤ ∑ j ∈ s, (x j ⬝ᵥ v) ^ 2 := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hvv : 0 ≤ v ⬝ᵥ v := by
    unfold dotProduct; exact Finset.sum_nonneg (fun a _ => mul_self_nonneg _)
  have h0 : v ⬝ᵥ v = 0 := by nlinarith [mul_nonneg hlam.le hvv]
  exact hv (dotProduct_self_eq_zero.mp h0)

/-- Leave-one-out identity derived from the ridge (`λ ≥ 0`) / OLS (`λ = 0`) normal equations.
`βloo` is any solution of the normal equations of the data with observation `i` removed. With
`A = λ I + ∑_j x_j x_jᵀ` invertible, `β̂ = A⁻¹ ∑ y_j x_j` and leverage `h = x_iᵀ A⁻¹ x_i`:
`(1 - h)(y_i - x_iᵀ βloo) = y_i - x_iᵀ β̂`. No self-consistency hypothesis is used (Sherman–Morrison
in its solved-system form); if `h ≠ 1` this is the familiar `(y_i - ŷ_i)/(1 - h)`. -/
theorem ridge_loo_identity {n p : ℕ} (x : Fin n → Fin p → ℝ) (y : Fin n → ℝ) (lam : ℝ)
    (hdet : IsUnit (ridgeGram x lam Finset.univ).det) (i : Fin n) (βloo : Fin p → ℝ)
    (hloo : ridgeGram x lam (Finset.univ.erase i) *ᵥ βloo = ridgeRhs x y (Finset.univ.erase i)) :
    let A := ridgeGram x lam Finset.univ
    let βhat := A⁻¹ *ᵥ ridgeRhs x y Finset.univ
    let h := x i ⬝ᵥ (A⁻¹ *ᵥ x i)
    (1 - h) * (y i - x i ⬝ᵥ βloo) = y i - x i ⬝ᵥ βhat ∧
    (h ≠ 1 → y i - x i ⬝ᵥ βloo = (y i - x i ⬝ᵥ βhat) / (1 - h)) := by
  intro A βhat h
  set r := y i - x i ⬝ᵥ βloo with hr
  -- A βloo = rhs - r x_i
  have hA : A *ᵥ βloo = ridgeRhs x y Finset.univ - r • x i := by
    ext a
    have h1 := ridgeGram_mulVec_apply x lam Finset.univ βloo a
    have h2 := ridgeGram_mulVec_apply x lam (Finset.univ.erase i) βloo a
    have h3 : (ridgeGram x lam (Finset.univ.erase i) *ᵥ βloo) a =
        ridgeRhs x y (Finset.univ.erase i) a := by rw [hloo]
    have h4 : ∑ j ∈ Finset.univ, x j a * (x j ⬝ᵥ βloo) =
        x i a * (x i ⬝ᵥ βloo) + ∑ j ∈ Finset.univ.erase i, x j a * (x j ⬝ᵥ βloo) :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
    have h5 : ridgeRhs x y Finset.univ a =
        y i * x i a + ridgeRhs x y (Finset.univ.erase i) a := by
      unfold ridgeRhs
      exact (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    show (A *ᵥ βloo) a = _
    rw [show (A *ᵥ βloo) a = lam * βloo a + ∑ j ∈ Finset.univ, x j a * (x j ⬝ᵥ βloo) from h1,
      h4, h5, hr]
    rw [h2] at h3
    linarith
  have hv : A *ᵥ (A⁻¹ *ᵥ x i) = x i := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
  have hβ : βloo = βhat - r • (A⁻¹ *ᵥ x i) := by
    have h2 : A⁻¹ *ᵥ (A *ᵥ βloo) = A⁻¹ *ᵥ (ridgeRhs x y Finset.univ - r • x i) := by rw [hA]
    rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul A hdet, Matrix.one_mulVec,
      Matrix.mulVec_sub, Matrix.mulVec_smul] at h2
    exact h2
  have hx : x i ⬝ᵥ βloo = x i ⬝ᵥ βhat - r * h := by
    rw [hβ, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  have key : (1 - h) * r = y i - x i ⬝ᵥ βhat := by
    have : r = y i - (x i ⬝ᵥ βhat - r * h) := by rw [← hx]
    linarith
  refine ⟨key, fun hne => ?_⟩
  have hne' : 1 - h ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  rw [eq_div_iff hne']
  linarith [key]

/-- For `λ > 0` the leverage satisfies `0 ≤ h < 1`. -/
theorem ridge_leverage_bounds {n p : ℕ} (x : Fin n → Fin p → ℝ) (lam : ℝ) (hlam : 0 < lam)
    (i : Fin n) :
    0 ≤ x i ⬝ᵥ ((ridgeGram x lam Finset.univ)⁻¹ *ᵥ x i) ∧
      x i ⬝ᵥ ((ridgeGram x lam Finset.univ)⁻¹ *ᵥ x i) < 1 := by
  have hdet := ridgeGram_det_isUnit x lam hlam Finset.univ
  set A := ridgeGram x lam Finset.univ with hA
  set v := A⁻¹ *ᵥ x i with hv
  have hAv : A *ᵥ v = x i := by
    rw [hv, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]
  have hq := ridgeGram_quad x lam Finset.univ v
  rw [← hA, hAv, dotProduct_comm v (x i)] at hq
  -- hq : x i ⬝ᵥ v = lam * (v ⬝ᵥ v) + ∑ j, (x j ⬝ᵥ v)^2
  set h := x i ⬝ᵥ v with hh
  have hvv : 0 ≤ v ⬝ᵥ v := by
    unfold dotProduct; exact Finset.sum_nonneg (fun a _ => mul_self_nonneg _)
  have hterm : h ^ 2 ≤ ∑ j, (x j ⬝ᵥ v) ^ 2 := by
    have := Finset.single_le_sum (f := fun j => (x j ⬝ᵥ v) ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
    simpa [hh] using this
  have hnn : 0 ≤ ∑ j, (x j ⬝ᵥ v) ^ 2 := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  refine ⟨by nlinarith [mul_nonneg hlam.le hvv], ?_⟩
  by_contra hge
  push Not at hge
  have hvv0 : v ⬝ᵥ v = 0 := by
    nlinarith [mul_nonneg hlam.le hvv]
  have hv0 : v = 0 := dotProduct_self_eq_zero.mp hvv0
  have : h = 0 := by rw [hh, hv0, dotProduct_zero]
  linarith

/-- For `λ > 0`: training squared error is at most the leave-one-out squared error, summed over all
observations, where `βloo i` solves the normal equations of the data without `i`. -/
theorem ridge_training_mse_le_loo_mse {n p : ℕ} (x : Fin n → Fin p → ℝ) (y : Fin n → ℝ)
    (lam : ℝ) (hlam : 0 < lam) (βloo : Fin n → Fin p → ℝ)
    (hloo : ∀ i, ridgeGram x lam (Finset.univ.erase i) *ᵥ βloo i =
      ridgeRhs x y (Finset.univ.erase i)) :
    let A := ridgeGram x lam Finset.univ
    let βhat := A⁻¹ *ᵥ ridgeRhs x y Finset.univ
    ∑ i, (y i - x i ⬝ᵥ βhat) ^ 2 ≤ ∑ i, (y i - x i ⬝ᵥ βloo i) ^ 2 := by
  intro A βhat
  have hdet := ridgeGram_det_isUnit x lam hlam Finset.univ
  refine Finset.sum_le_sum (fun i _ => ?_)
  obtain ⟨h0, h1⟩ := ridge_leverage_bounds x lam hlam i
  obtain ⟨key, _⟩ := ridge_loo_identity x y lam hdet i (βloo i) (hloo i)
  set h := x i ⬝ᵥ (A⁻¹ *ᵥ x i) with hh
  set r := y i - x i ⬝ᵥ βloo i with hr
  have hpos : 0 < 1 - h := by linarith
  have hsq : (y i - x i ⬝ᵥ βhat) ^ 2 = (1 - h) ^ 2 * r ^ 2 := by rw [← key]; ring
  rw [hsq]
  have hle : (1 - h) ^ 2 ≤ 1 := by nlinarith
  nlinarith [sq_nonneg r]

end Formal.Stats.SplitLeakage
