import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Three-Axis Noise Scaling, Ridge Effective Degrees of Freedom, and Mallows Cp

Kernel-checked Lean 4.34.1 / Mathlib theorems for three-axis data/parameter/noise
error floors, ridge effective degrees-of-freedom monotonicity and rank caps,
exact Mallows Cp risk identity, symmetric Chinchilla AM-GM compute allocation,
and noise-dominated capacity overfitting.
-/

namespace Formal.Stats.NoiseScaling

open scoped BigOperators

/-- Theorem 1 (Three-Axis Scaling Risk Floor):
For irreducible risk `E0 ≥ 0`, positive data and parameter scaling terms
`A N^(-α)`, `B P^(-β)`, and positive noise-overfitting term `σ^2 df / N`, total
risk strictly exceeds `E0 + σ^2 df / N` and strictly decreases as `P` increases. -/
theorem three_axis_err_floor (E0 A B N P1 P2 alpha beta sig df : ℝ)
    (hA : 0 < A) (hB : 0 < B) (hN : 0 < N)
    (hP1 : 0 < P1) (hP12 : P1 < P2) (hbeta : 0 < beta)
    (hsig : 0 < sig) (hdf : 0 < df) :
    let L := fun P => E0 + A * N ^ (-alpha) + B * P ^ (-beta) + sig ^ 2 * df / N
    (E0 + sig ^ 2 * df / N < L P1) ∧
    (L P2 < L P1) := by
  dsimp only
  have h1 : 0 < A * N ^ (-alpha) := mul_pos hA (Real.rpow_pos_of_pos hN _)
  have h2 : 0 < B * P1 ^ (-beta) := mul_pos hB (Real.rpow_pos_of_pos hP1 _)
  have hP2 : 0 < P2 := lt_trans hP1 hP12
  have hpow : P2 ^ (-beta) < P1 ^ (-beta) := by
    rw [Real.rpow_neg (le_of_lt hP2), Real.rpow_neg (le_of_lt hP1)]
    exact (inv_lt_inv₀ (Real.rpow_pos_of_pos hP2 beta) (Real.rpow_pos_of_pos hP1 beta)).mpr
      (Real.rpow_lt_rpow (le_of_lt hP1) hP12 hbeta)
  have hdec : B * P2 ^ (-beta) < B * P1 ^ (-beta) := mul_lt_mul_of_pos_left hpow hB
  have hnoise : 0 < sig ^ 2 * df / N := by positivity
  exact ⟨by linarith, by linarith⟩

/-- Theorem 2 (Ridge Effective Degrees of Freedom Monotonicity and Rank Cap):
For singular values `s : ι → ℝ` and ridge penalties `0 < λ₁ < λ₂`,
`df(λ) = ∑ i, s_i^2 / (s_i^2 + λ)` satisfies `0 ≤ df(λ₁) ≤ |ι|` and
`df(λ₂) ≤ df(λ₁)`, with strict decrease whenever some `s i ≠ 0`. -/
theorem ridge_df_monotone {ι : Type*} [Fintype ι] (s : ι → ℝ) (lam1 lam2 : ℝ)
    (hl1 : 0 < lam1) (h12 : lam1 < lam2) :
    let df := fun lam => ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam)
    (0 ≤ df lam1 ∧ df lam1 ≤ (Fintype.card ι : ℝ)) ∧
    (df lam2 ≤ df lam1) ∧
    ((∃ i, s i ≠ 0) → df lam2 < df lam1) := by
  dsimp only
  have hl2 : 0 < lam2 := lt_trans hl1 h12
  have hnn : 0 ≤ ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) := by
    apply Finset.sum_nonneg
    intro i _
    exact div_nonneg (sq_nonneg _) (by nlinarith [sq_nonneg (s i)])
  have hcap : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) ≤ (Fintype.card ι : ℝ) := by
    have hsum : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) ≤ ∑ _i : ι, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro i _
      have hd : 0 < s i ^ 2 + lam1 := by nlinarith [sq_nonneg (s i)]
      rw [div_le_one hd]
      linarith
    simpa using hsum
  have hterm_le : ∀ i : ι, s i ^ 2 / (s i ^ 2 + lam2) ≤ s i ^ 2 / (s i ^ 2 + lam1) := by
    intro i
    have hd1 : 0 < s i ^ 2 + lam1 := by nlinarith [sq_nonneg (s i)]
    exact div_le_div_of_nonneg_left (sq_nonneg (s i)) hd1 (by linarith)
  have hle : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam2) ≤ ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) :=
    Finset.sum_le_sum (fun i _ => hterm_le i)
  have hstrict : (∃ i, s i ≠ 0) →
      ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam2) < ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) := by
    rintro ⟨i0, hi0⟩
    apply Finset.sum_lt_sum (fun i _ => hterm_le i)
    refine ⟨i0, Finset.mem_univ i0, ?_⟩
    have hd1 : 0 < s i0 ^ 2 + lam1 := by nlinarith [sq_nonneg (s i0)]
    exact div_lt_div_of_pos_left (sq_pos_of_ne_zero hi0) hd1 (by linarith)
  exact ⟨⟨hnn, hcap⟩, hle, hstrict⟩

/-- Theorem 3 (Exact Mallows Cp Unbiased Risk Identity):
When `E_RSS = (n - p) σ^2 + B^2` (`σ > 0`), Mallows' statistic satisfies
`E_RSS / σ^2 - n + 2 p = p + B^2 / σ^2`, which is `≥ p` with equality iff `B = 0`. -/
theorem mallows_cp_identity (n p sig B : ℝ) (hsig : 0 < sig) :
    let erss := (n - p) * sig ^ 2 + B ^ 2
    (erss / sig ^ 2 - n + 2 * p = p + B ^ 2 / sig ^ 2) ∧
    (p ≤ erss / sig ^ 2 - n + 2 * p) ∧
    (erss / sig ^ 2 - n + 2 * p = p ↔ B = 0) := by
  dsimp only
  have hs2 : 0 < sig ^ 2 := sq_pos_of_pos hsig
  have hid : ((n - p) * sig ^ 2 + B ^ 2) / sig ^ 2 - n + 2 * p = p + B ^ 2 / sig ^ 2 := by
    field_simp [ne_of_gt hs2]
    ring
  rw [hid]
  have hnn : 0 ≤ B ^ 2 / sig ^ 2 := div_nonneg (sq_nonneg B) (le_of_lt hs2)
  refine ⟨rfl, by linarith, ?_⟩
  constructor
  · intro h
    have h0 : B ^ 2 / sig ^ 2 = 0 := by linarith
    rw [div_eq_zero_iff] at h0
    rcases h0 with hB2 | hs0
    · exact sq_eq_zero_iff.mp hB2
    · exact absurd hs0 (ne_of_gt hs2)
  · intro hB
    simp [hB]

/-- Theorem 4 (Compute-Optimal Symmetric Power-Law Allocation):
Under fixed compute `6 N P = C` (`A, B, C, N, P, α > 0`), symmetric scaling
loss `A N^(-α) + B P^(-α)` obeys the sharp AM-GM lower floor
`2 √(A B) (C / 6)^(-α / 2) ≤ A N^(-α) + B P^(-α)`. -/
theorem chinchilla_amgm_opt (A B C N P alpha : ℝ)
    (hA : 0 < A) (hB : 0 < B) (hC : 0 < C) (hN : 0 < N) (hP : 0 < P)
    (hcomp : 6 * N * P = C) :
    2 * Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2)) ≤ A * N ^ (-alpha) + B * P ^ (-alpha) := by
  have hx : 0 < A * N ^ (-alpha) := mul_pos hA (Real.rpow_pos_of_pos hN _)
  have hy : 0 < B * P ^ (-alpha) := mul_pos hB (Real.rpow_pos_of_pos hP _)
  have hNP : N * P = C / 6 := by linarith
  have hC6 : 0 < C / 6 := by linarith
  have hprod : (A * N ^ (-alpha)) * (B * P ^ (-alpha)) =
      (Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2))) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity),
        ← Real.rpow_natCast ((C / 6) ^ (-(alpha / 2))) 2,
        ← Real.rpow_mul (le_of_lt hC6)]
    have hexp : -(alpha / 2) * (2 : ℕ) = -alpha := by push_cast; ring
    rw [hexp, ← hNP, Real.mul_rpow (le_of_lt hN) (le_of_lt hP)]
    ring
  have hnn : 0 ≤ Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2)) := by positivity
  have hamgm : 2 * Real.sqrt ((A * N ^ (-alpha)) * (B * P ^ (-alpha))) ≤
      A * N ^ (-alpha) + B * P ^ (-alpha) := by
    have hsq : 0 ≤ (Real.sqrt (A * N ^ (-alpha)) - Real.sqrt (B * P ^ (-alpha))) ^ 2 := sq_nonneg _
    have hmul := Real.sqrt_mul (le_of_lt hx) (B * P ^ (-alpha))
    rw [sub_sq, Real.sq_sqrt (le_of_lt hx), Real.sq_sqrt (le_of_lt hy)] at hsq
    nlinarith [hmul]
  rw [hprod, Real.sqrt_sq hnn] at hamgm
  linarith

/-- Theorem 5 (Noise-Dominated Capacity Overfitting):
At fixed sample size `N > 0` and noise variance `σ^2 > 0`, increasing effective
degrees of freedom `df1 < df2` without bias reduction strictly raises risk by
`σ^2 (df2 - df1) / N > 0`. -/
theorem noise_overfit_regime (E0 B2 N sig df1 df2 : ℝ)
    (hN : 0 < N) (hsig : 0 < sig) (h12 : df1 < df2) :
    let R := fun df => E0 + B2 + sig ^ 2 * df / N
    (R df1 < R df2) ∧
    (R df2 - R df1 = sig ^ 2 * (df2 - df1) / N) := by
  dsimp only
  have hs2 : 0 < sig ^ 2 := sq_pos_of_pos hsig
  have hdiff : (E0 + B2 + sig ^ 2 * df2 / N) - (E0 + B2 + sig ^ 2 * df1 / N) =
      sig ^ 2 * (df2 - df1) / N := by ring
  have hpos : 0 < sig ^ 2 * (df2 - df1) / N := div_pos (mul_pos hs2 (by linarith)) hN
  exact ⟨by linarith, hdiff⟩

end Formal.Stats.NoiseScaling
