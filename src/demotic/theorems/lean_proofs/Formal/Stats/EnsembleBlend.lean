import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Ensemble Blending: Ambiguity Decomposition, Equicorrelated Variance, Two-Predictor Blends

Elementary results on blends of predictors (all real-valued, finite):
1. `krogh_vedelsby_id`: Krogh–Vedelsby (1995) ambiguity identity for any real weights `w` with
   `∑ w = 1`: `(f̄ - y)² = ∑ w_i (f_i - y)² - ∑ w_i (f_i - f̄)²`; `krogh_vedelsby_le`: for `w ≥ 0`,
   `(f̄ - y)² ≤ ∑ w_i (f_i - y)²`.
2. `equicorr_var_from_cov`: the variance `w'Σw` of the equal-weight blend of `M` predictors with
   covariance matrix `σ²` on the diagonal and `ρσ²` off it equals `σ²(ρ + (1-ρ)/M)`;
   `equicorr_var_floor`: that expression lies in `[ρσ², σ²]` and decreases in `M`.
3. `weak_uncorr_improves`: the variance `(1-t)² v₁ + t² v₂` of a blend of independent predictors
   is a quadratic with unique minimizer `v₁/(v₁+v₂)` and minimum `v₁v₂/(v₁+v₂)`.
4. `prob_blend_beats_avg`: AM-GM / Jensen for the log.
5. `neg_weight_var_blowup`: variance of the extrapolating blend `(1+α, -α)` of independent
   equal-variance predictors.
-/

namespace Formal.Stats.EnsembleBlend

open scoped BigOperators

/-- **Krogh–Vedelsby ambiguity identity.** For `M` predictors `f : Fin M → ℝ`, any real weights
`w : Fin M → ℝ` with `∑ i, w i = 1` (no sign condition), target `y : ℝ`, and
`fbar = ∑ i, w i * f i`:
`(fbar - y)^2 = (∑ i, w i * (f i - y)^2) - ∑ i, w i * (f i - fbar)^2`. -/
theorem krogh_vedelsby_id {M : ℕ} (w f : Fin M → ℝ) (y : ℝ)
    (hsum : ∑ i : Fin M, w i = 1) :
    let fbar : ℝ := ∑ i : Fin M, w i * f i
    (fbar - y) ^ 2 = (∑ i : Fin M, w i * (f i - y) ^ 2) - ∑ i : Fin M, w i * (f i - fbar) ^ 2 := by
  intro fbar
  have hdiff : ∀ i : Fin M,
      w i * (f i - y) ^ 2 - w i * (f i - fbar) ^ 2 =
        2 * (fbar - y) * (w i * f i) + (y ^ 2 - fbar ^ 2) * w i := by
    intro i; ring
  symm
  calc (∑ i : Fin M, w i * (f i - y) ^ 2) - ∑ i : Fin M, w i * (f i - fbar) ^ 2
      = ∑ i : Fin M, (w i * (f i - y) ^ 2 - w i * (f i - fbar) ^ 2) :=
        (Finset.sum_sub_distrib _ _).symm
    _ = ∑ i : Fin M, (2 * (fbar - y) * (w i * f i) + (y ^ 2 - fbar ^ 2) * w i) := by
        simp_rw [hdiff]
    _ = 2 * (fbar - y) * fbar + (y ^ 2 - fbar ^ 2) * (∑ i : Fin M, w i) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ = (fbar - y) ^ 2 := by rw [hsum]; ring

/-- **Ensemble error is at most the weighted average error** for nonnegative weights summing
to `1` (consequence of `krogh_vedelsby_id` and nonnegativity of the ambiguity term). -/
theorem krogh_vedelsby_le {M : ℕ} (w f : Fin M → ℝ) (y : ℝ)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    let fbar : ℝ := ∑ i : Fin M, w i * f i
    (fbar - y) ^ 2 ≤ ∑ i : Fin M, w i * (f i - y) ^ 2 := by
  intro fbar
  have hid := krogh_vedelsby_id w f y hsum
  have hamb : 0 ≤ ∑ i : Fin M, w i * (f i - fbar) ^ 2 :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  simp only at hid
  linarith

/-- **Theorem 2 (Equicorrelated Ensemble Variance Irreducible Floor).**
For `M ≥ 1` equicorrelated models with variance `σ2 > 0` and pairwise correlation `ρ ∈ [0, 1]`,
ensemble variance `V(M) = σ2 * (ρ + (1 - ρ) / M)` satisfies `ρ * σ2 ≤ V(M) ≤ σ2`, with strict
lower bound `ρ * σ2 < V(M)` whenever `ρ < 1`, and monotonicity `V(M + 1) ≤ V(M)`. -/
theorem equicorr_var_floor {M : ℕ} (hM : 1 ≤ M) {σ2 ρ : ℝ}
    (hσ : 0 < σ2) (_hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    let V : ℕ → ℝ := fun m => σ2 * (ρ + (1 - ρ) / (m : ℝ))
    ρ * σ2 ≤ V M ∧ V M ≤ σ2 ∧ (ρ < 1 → ρ * σ2 < V M) ∧ V (M + 1) ≤ V M := by
  intro V
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast (by omega : 0 < M)
  have hM1 : (1 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have hMsucc : (0 : ℝ) < ((M + 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < M + 1)
  have h1m : 0 ≤ 1 - ρ := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [V]
    have : 0 ≤ (1 - ρ) / (M : ℝ) := div_nonneg h1m (le_of_lt hMpos)
    nlinarith
  · dsimp [V]
    have hdiv : (1 - ρ) / (M : ℝ) ≤ 1 - ρ := div_le_self h1m hM1
    nlinarith
  · intro hlt
    dsimp [V]
    have : 0 < (1 - ρ) / (M : ℝ) := div_pos (by linarith) hMpos
    nlinarith
  · dsimp [V]
    have hle : (M : ℝ) ≤ ((M + 1 : ℕ) : ℝ) := by exact_mod_cast (Nat.le_succ M)
    have hdiv : (1 - ρ) / ((M + 1 : ℕ) : ℝ) ≤ (1 - ρ) / (M : ℝ) :=
      div_le_div_of_nonneg_left h1m hMpos hle
    nlinarith

/-- **Theorem 3 (Independent Weak Predictor Always Strictly Reduces Optimal Blend MSE).**
For two uncorrelated predictors of variances `σ₁^2 > 0` and `σ₂^2 > 0`, blending with weight
`w* = σ₁^2 / (σ₁^2 + σ₂^2)` achieves exact global minimum MSE
`V(w*) = σ₁^2 * σ₂^2 / (σ₁^2 + σ₂^2)`, strictly below BOTH `σ₁^2` and `σ₂^2`. -/
theorem weak_uncorr_improves {v₁ v₂ w : ℝ} (h1 : 0 < v₁) (h2 : 0 < v₂) :
    let wStar : ℝ := v₁ / (v₁ + v₂)
    let V : ℝ → ℝ := fun t => (1 - t) ^ 2 * v₁ + t ^ 2 * v₂
    V wStar = v₁ * v₂ / (v₁ + v₂) ∧
      V w = V wStar + (v₁ + v₂) * (w - wStar) ^ 2 ∧
      V wStar < v₁ ∧ V wStar < v₂ := by
  intro wStar V
  have hsum : 0 < v₁ + v₂ := by linarith
  have hVs : V wStar = v₁ * v₂ / (v₁ + v₂) := by
    dsimp [V, wStar]; field_simp [ne_of_gt hsum]; ring
  have hq : V w = V wStar + (v₁ + v₂) * (w - wStar) ^ 2 := by
    rw [hVs]; dsimp [V, wStar]; field_simp [ne_of_gt hsum]; ring
  have hlt1 : V wStar < v₁ := by rw [hVs, div_lt_iff₀ hsum]; nlinarith
  have hlt2 : V wStar < v₂ := by rw [hVs, div_lt_iff₀ hsum]; nlinarith
  exact ⟨hVs, hq, hlt1, hlt2⟩

/-- **Theorem 4 (Arithmetic Probability Blending Strictly Beats Average Log-Loss).**
For distinct positive predicted probabilities `p₁ > 0`, `p₂ > 0` (`p₁ ≠ p₂`):
`-ln((p₁ + p₂) / 2) < -(ln p₁ + ln p₂) / 2`. -/
theorem prob_blend_beats_avg {p₁ p₂ : ℝ} (h1 : 0 < p₁) (h2 : 0 < p₂) (hne : p₁ ≠ p₂) :
    -Real.log ((p₁ + p₂) / 2) < -(Real.log p₁ + Real.log p₂) / 2 := by
  have hprod : 0 < p₁ * p₂ := mul_pos h1 h2
  have ham_gt : p₁ * p₂ < ((p₁ + p₂) / 2) ^ 2 := by
    have hdiff : ((p₁ + p₂) / 2) ^ 2 - p₁ * p₂ = ((p₁ - p₂) / 2) ^ 2 := by ring
    have hpos : 0 < ((p₁ - p₂) / 2) ^ 2 := sq_pos_of_ne_zero (by intro h; apply hne; linarith)
    linarith
  have hlog_lt : Real.log (p₁ * p₂) < Real.log (((p₁ + p₂) / 2) ^ 2) :=
    Real.log_lt_log hprod ham_gt
  rw [Real.log_mul (ne_of_gt h1) (ne_of_gt h2), Real.log_pow] at hlog_lt
  push_cast at hlog_lt
  linarith

/-- **Theorem 5 (Extrapolative Negative-Weight Blending Variance Amplification).**
For two equal-variance independent models (`σ^2 > 0`) blended with extrapolative weights
`w₁ = 1 + α` and `w₂ = -α` (`α > 0`), ensemble variance equals `(1 + 2 α + 2 α^2) * σ^2`,
strictly exceeding single-model variance `σ^2` (and exceeding equal-weight variance `σ^2 / 2`). -/
theorem neg_weight_var_blowup {σ2 α : ℝ} (hσ : 0 < σ2) (hα : 0 < α) :
    ((1 + α) ^ 2 + (-α) ^ 2) * σ2 = (1 + 2 * α + 2 * α ^ 2) * σ2 ∧
      σ2 < ((1 + α) ^ 2 + (-α) ^ 2) * σ2 := by
  have hid : ((1 + α) ^ 2 + (-α) ^ 2) * σ2 = (1 + 2 * α + 2 * α ^ 2) * σ2 := by ring
  refine ⟨hid, ?_⟩
  rw [hid]
  nlinarith [sq_nonneg α]

/-- **Equicorrelated variance derived from the covariance matrix.** For `M ≥ 1`, covariance
`Cov i j = σ²` if `i = j` and `ρσ²` otherwise, and equal weights `1/M`, the blend variance
`∑ i, ∑ j, (1/M)(1/M) Cov i j` equals `σ² (ρ + (1 - ρ)/M)`. -/
theorem equicorr_var_from_cov {M : ℕ} (hM : 1 ≤ M) (σ2 ρ : ℝ) :
    ∑ i : Fin M, ∑ j : Fin M,
      (1 / (M : ℝ)) * (1 / (M : ℝ)) * (if i = j then σ2 else ρ * σ2) =
      σ2 * (ρ + (1 - ρ) / (M : ℝ)) := by
  have hMne : (M : ℝ) ≠ 0 := by exact_mod_cast (by omega : M ≠ 0)
  have hpt : ∀ i j : Fin M, (1 / (M : ℝ)) * (1 / (M : ℝ)) * (if i = j then σ2 else ρ * σ2) =
      ρ * σ2 / (M : ℝ) ^ 2 + (if i = j then (1 - ρ) * σ2 / (M : ℝ) ^ 2 else 0) := by
    intro i j
    split_ifs <;> field_simp <;> ring
  simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  simp
  field_simp

end Formal.Stats.EnsembleBlend
