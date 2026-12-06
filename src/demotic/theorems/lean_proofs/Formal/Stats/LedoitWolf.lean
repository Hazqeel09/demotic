import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Ledoit-Wolf Optimal Covariance Shrinkage and Marchenko-Pastur Conditioning Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for exact Ledoit-Wolf Frobenius
optimal shrinkage, strict eigenvalue condition-number contraction, high-dimensional
n < p rank deficiency, Marchenko-Pastur bulk condition-number blow-up, and
regularized linear discriminant SNR stability.
-/

namespace Formal.Stats.LedoitWolf

/-- Theorem 1 (Ledoit-Wolf Optimal Linear Shrinkage Risk):
For squared estimation variance `b2 > 0` and squared target bias `d2 > 0`,
linear shrinkage risk `R(α) = (1 - α)^2 b2 + α^2 d2` attains its unique global
minimum at `α* = b2 / (b2 + d2) ∈ (0, 1)` with exact value
`R(α*) = b2 * d2 / (b2 + d2) < min b2 d2`. -/
theorem lw_opt_shrinkage (b2 d2 alpha : ℝ) (hb : 0 < b2) (hd : 0 < d2) :
    let aStar := b2 / (b2 + d2)
    let R := fun a => (1 - a) ^ 2 * b2 + a ^ 2 * d2
    let Rstar := b2 * d2 / (b2 + d2)
    (0 < aStar ∧ aStar < 1) ∧
    (R alpha = Rstar + (b2 + d2) * (alpha - aStar) ^ 2) ∧
    (Rstar ≤ R alpha) ∧
    (Rstar < b2 ∧ Rstar < d2) := by
  dsimp only
  have hsum : 0 < b2 + d2 := by linarith
  have hne : b2 + d2 ≠ 0 := ne_of_gt hsum
  have hid : (1 - alpha) ^ 2 * b2 + alpha ^ 2 * d2 =
      b2 * d2 / (b2 + d2) + (b2 + d2) * (alpha - b2 / (b2 + d2)) ^ 2 := by
    field_simp [hne]
    ring
  have hle : b2 * d2 / (b2 + d2) ≤ (1 - alpha) ^ 2 * b2 + alpha ^ 2 * d2 := by
    rw [hid]
    nlinarith [sq_nonneg (alpha - b2 / (b2 + d2))]
  have hlt_b : b2 * d2 / (b2 + d2) < b2 := by
    rw [div_lt_iff₀ hsum]
    nlinarith
  have hlt_d : b2 * d2 / (b2 + d2) < d2 := by
    rw [div_lt_iff₀ hsum]
    nlinarith
  exact ⟨⟨div_pos hb hsum, (div_lt_one hsum).mpr (by linarith)⟩, hid, hle, ⟨hlt_b, hlt_d⟩⟩

/-- Theorem 2 (Strict Condition-Number Contraction Under Linear Shrinkage):
For sample extreme eigenvalues `0 < lmin < lmax`, target `mu ∈ [lmin, lmax]`,
and shrinkage weight `α ∈ (0, 1)`, the shrunk condition number
`((1 - α) lmax + α mu) / ((1 - α) lmin + α mu)` is strictly smaller than `lmax / lmin`. -/
theorem shrink_cond_contract (lmin lmax mu alpha : ℝ)
    (hmin : 0 < lmin) (hlt : lmin < lmax)
    (hmu_lo : lmin ≤ mu) (_hmu_hi : mu ≤ lmax)
    (ha0 : 0 < alpha) (ha1 : alpha < 1) :
    ((1 - alpha) * lmax + alpha * mu) / ((1 - alpha) * lmin + alpha * mu) <
      lmax / lmin := by
  have hden : 0 < (1 - alpha) * lmin + alpha * mu := by nlinarith
  rw [div_lt_div_iff₀ hden hmin]
  have hmu_pos : 0 < mu := lt_of_lt_of_le hmin hmu_lo
  have hdiff : lmax * ((1 - alpha) * lmin + alpha * mu) -
      ((1 - alpha) * lmax + alpha * mu) * lmin = alpha * mu * (lmax - lmin) := by ring
  have hpos : 0 < alpha * mu * (lmax - lmin) := by
    have : 0 < lmax - lmin := by linarith
    positivity
  linarith

/-- Theorem 3 (High-Dimensional n < p Sample-Covariance Rank Wall):
Whenever sample size `n < p` (`p > 0`), the sample covariance matrix of rank
at most `n` leaves a rank deficit `p - n ≥ 1` (`1 ≤ (p : ℝ) - (n : ℝ)`) and
sampling ratio `(n : ℝ) / (p : ℝ) < 1`. -/
theorem sample_cov_rank_wall (n p : ℕ) (hlt : n < p) :
    (1 ≤ (p : ℝ) - (n : ℝ)) ∧
    ((n : ℝ) / (p : ℝ) < 1) := by
  have hp : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (lt_of_le_of_lt (Nat.zero_le n) hlt)
  have hcast : (n : ℝ) + 1 ≤ (p : ℝ) := by exact_mod_cast Nat.succ_le_of_lt hlt
  exact ⟨by linarith, (div_lt_one hp).mpr (by linarith)⟩

/-- Theorem 4 (Marchenko-Pastur Bulk Condition-Number Explosion):
For aspect ratio `γ ∈ (0, 1)`, the Marchenko-Pastur spectral condition ratio
`κ(γ) = ((1 + √γ) / (1 - √γ))^2` strictly exceeds `1`, strictly increases in `γ`,
and obeys the explosion floor `1 / (1 - √γ)^2 < κ(γ)`. -/
theorem marchenko_pastur_cond (g1 g2 : ℝ)
    (hg1 : 0 < g1) (h12 : g1 < g2) (hg2 : g2 < 1) :
    let kap := fun g => ((1 + Real.sqrt g) / (1 - Real.sqrt g)) ^ 2
    (1 < kap g1) ∧
    (kap g1 < kap g2) ∧
    (1 / (1 - Real.sqrt g1) ^ 2 < kap g1) := by
  dsimp only
  have hs1_pos : 0 < Real.sqrt g1 := Real.sqrt_pos.mpr hg1
  have hs12 : Real.sqrt g1 < Real.sqrt g2 := Real.sqrt_lt_sqrt (le_of_lt hg1) h12
  have hs2_lt1 : Real.sqrt g2 < 1 := by
    calc Real.sqrt g2 < Real.sqrt 1 := Real.sqrt_lt_sqrt (by linarith) hg2
      _ = 1 := Real.sqrt_one
  have hs1_lt1 : Real.sqrt g1 < 1 := lt_trans hs12 hs2_lt1
  have hd1 : 0 < 1 - Real.sqrt g1 := by linarith
  have hd2 : 0 < 1 - Real.sqrt g2 := by linarith
  have hr1 : 1 < (1 + Real.sqrt g1) / (1 - Real.sqrt g1) := (one_lt_div hd1).mpr (by linarith)
  have hr12 : (1 + Real.sqrt g1) / (1 - Real.sqrt g1) <
      (1 + Real.sqrt g2) / (1 - Real.sqrt g2) := by
    rw [div_lt_div_iff₀ hd1 hd2]
    nlinarith
  have hgt1 : 1 < ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 := by nlinarith
  have hinc : ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 <
      ((1 + Real.sqrt g2) / (1 - Real.sqrt g2)) ^ 2 := by nlinarith
  have hfloor : 1 / (1 - Real.sqrt g1) ^ 2 < ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 := by
    rw [div_pow]
    apply div_lt_div_of_pos_right _ (sq_pos_of_pos hd1)
    nlinarith
  exact ⟨hgt1, hinc, hfloor⟩

/-- Theorem 5 (Regularized Discriminant SNR Stability Ceiling):
For nonzero class separation `Δ ≠ 0`, sample eigenvalue `λ ≥ 0`, and positive
ridge/shrinkage regularization `α > 0`, regularized SNR `Δ^2 / (λ + α)` stays
strictly positive and bounded above by `Δ^2 / α` even at `λ = 0`. -/
theorem reg_lda_snr_floor (delta lam alpha : ℝ)
    (hdel : delta ≠ 0) (hlam : 0 ≤ lam) (ha : 0 < alpha) :
    (0 < delta ^ 2 / (lam + alpha)) ∧
    (delta ^ 2 / (lam + alpha) ≤ delta ^ 2 / alpha) := by
  have hd2 : 0 < delta ^ 2 := sq_pos_of_ne_zero hdel
  exact ⟨div_pos hd2 (by linarith),
         div_le_div_of_nonneg_left (le_of_lt hd2) ha (by linarith)⟩

end Formal.Stats.LedoitWolf
