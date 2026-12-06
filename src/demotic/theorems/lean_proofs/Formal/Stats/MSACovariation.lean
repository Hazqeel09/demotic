import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-!
# MSA covariation: effective depth, linear Markov chain partial correlation, 2x2 precision

* Result 1: sequence-reweighting effective depth `N_eff = ∑ 1/m_i` (elementary bounds).
* Results 2-4: second-moment structure of a *linear* (wide-sense Markov) chain `X1 → X2 → X3`.
  Not every Markov chain has zero partial correlation: with `X2` uniform on `{-1,0,1}` and
  `X1 = X3 = X2^2` the partial covariance is `2/9`; the linear-innovation hypothesis is essential.
  Centered square-integrable random variables are modelled as vectors of a real inner product
  space `E` (covariance = inner product, uncorrelated = orthogonal).  The partial correlation of
  `x1, x3` given `x2` is *defined* as the correlation of the residuals after orthogonal projection
  onto `x2` (the standard definition); it is not assumed to vanish.  For jointly Gaussian
  variables a zero partial correlation is equivalent to conditional independence
  (cited, not formalized).
* Result 5: the standard 2x2 inverse of a correlation matrix and its Schur-complement form.
* Results 6-7: arithmetic on two given formulas (asymptotic variance of a sample correlation;
  an ad hoc counting model for PPV).
-/

namespace Formal.Stats.MSACovariation

open scoped BigOperators

/-- Real inner product (covariance of centered variables). -/
local notation "⟪" x ", " y "⟫_ℝ" => inner ℝ x y

section Chain

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Residual of `x` after orthogonal projection onto `z`: `x - (⟪x,z⟫/⟪z,z⟫) z`. -/
noncomputable def resid (x z : E) : E := x - (⟪x, z⟫_ℝ / ⟪z, z⟫_ℝ) • z

/-- Partial covariance of `x` and `y` given `z`: covariance of the two residuals. -/
noncomputable def partialCov (x y z : E) : ℝ := ⟪resid x z, resid y z⟫_ℝ

/-- Correlation `⟪x,y⟫ / (‖x‖ ‖y‖)`. -/
noncomputable def corr (x y : E) : ℝ := ⟪x, y⟫_ℝ / (‖x‖ * ‖y‖)

/-- Partial correlation of `x, y` given `z`: correlation of the residuals. -/
noncomputable def partialCorr (x y z : E) : ℝ := corr (resid x z) (resid y z)

/-- **Result 2 (partial covariance formula; textbook, e.g. Anderson 2003 §2.5).**
For `⟪z,z⟫ ≠ 0`: `partialCov x y z = ⟪x,y⟫ - ⟪x,z⟫ ⟪z,y⟫ / ⟪z,z⟫`. -/
theorem partialCov_formula (x y z : E) (hz : ⟪z, z⟫_ℝ ≠ 0) :
    partialCov x y z = ⟪x, y⟫_ℝ - ⟪x, z⟫_ℝ * ⟪z, y⟫_ℝ / ⟪z, z⟫_ℝ := by
  unfold partialCov resid
  simp only [inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
    RCLike.conj_to_real, real_inner_comm z x]
  field_simp
  ring

/-- **Result 3a (exact partial covariance along a linear chain).**
If `x2 ≠ 0`, `x3 = b • x2 + e3` and `⟪x2,e3⟫ = 0`, then `partialCov x1 x3 x2 = ⟪x1,e3⟫`; hence
the partial covariance vanishes iff `e3` is uncorrelated with `x1`. -/
theorem partialCov_chain (x1 x2 x3 e3 : E) (b : ℝ) (hx2 : x2 ≠ 0)
    (hx3 : x3 = b • x2 + e3) (h2 : ⟪x2, e3⟫_ℝ = 0) :
    partialCov x1 x3 x2 = ⟪x1, e3⟫_ℝ ∧ (partialCov x1 x3 x2 = 0 ↔ ⟪x1, e3⟫_ℝ = 0) := by
  have hz : ⟪x2, x2⟫_ℝ ≠ 0 := by
    rw [real_inner_self_eq_norm_sq]; exact pow_ne_zero 2 (norm_ne_zero_iff.mpr hx2)
  have hx13 : ⟪x1, x3⟫_ℝ = b * ⟪x1, x2⟫_ℝ + ⟪x1, e3⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right]
  have hx23 : ⟪x2, x3⟫_ℝ = b * ⟪x2, x2⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right, h2, add_zero]
  have h : partialCov x1 x3 x2 = ⟪x1, e3⟫_ℝ := by
    rw [partialCov_formula x1 x3 x2 hz, hx13, hx23]
    field_simp
    ring
  exact ⟨h, by rw [h]⟩

/-- **Result 3 (zero partial correlation along a linear chain).**
Let `x3 = b • x2 + e3` where the innovation `e3` is uncorrelated with `x1` and with `x2`
(`⟪x1,e3⟫ = ⟪x2,e3⟫ = 0`), and `x2 ≠ 0`.  Then `partialCov x1 x3 x2 = 0` and hence the partial
correlation of `x1, x3` given `x2` is `0`.  Convention: if a residual is `0` the partial
correlation is undefined and `corr` returns `0` (`0/0 = 0` in Lean); the covariance statement
is unaffected.  Honest scope: by `partialCov_chain` the partial covariance equals `⟪x1,e3⟫`
exactly, so the hypothesis `⟪x1,e3⟫ = 0` is equivalent to the conclusion; the theorem restates
the linear-innovation assumption, it does not derive zero partial correlation from a weaker
Markov property (which is false in general). -/
theorem markov_partial_zero (x1 x2 x3 e3 : E) (b : ℝ) (hx2 : x2 ≠ 0)
    (hx3 : x3 = b • x2 + e3) (h1 : ⟪x1, e3⟫_ℝ = 0) (h2 : ⟪x2, e3⟫_ℝ = 0) :
    partialCov x1 x3 x2 = 0 ∧ partialCorr x1 x3 x2 = 0 := by
  have hz : ⟪x2, x2⟫_ℝ ≠ 0 := by
    rw [real_inner_self_eq_norm_sq]; exact pow_ne_zero 2 (norm_ne_zero_iff.mpr hx2)
  have hx13 : ⟪x1, x3⟫_ℝ = b * ⟪x1, x2⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right, h1, add_zero]
  have hx23 : ⟪x2, x3⟫_ℝ = b * ⟪x2, x2⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right, h2, add_zero]
  have hpc : partialCov x1 x3 x2 = 0 := by
    rw [partialCov_formula x1 x3 x2 hz, hx13, hx23]
    field_simp
    ring
  refine ⟨hpc, ?_⟩
  unfold partialCorr corr
  have : ⟪resid x1 x2, resid x3 x2⟫_ℝ = 0 := hpc
  rw [this, zero_div]

/-- **Result 4 (the marginal correlation factorizes along the chain; nonzero).**
Under the hypotheses of Result 3, if `x1, x2, x3` are nonzero then
`corr x1 x3 = corr x1 x2 * corr x2 x3`; and if moreover `b ≠ 0` and `⟪x1,x2⟫ ≠ 0` then
`corr x1 x3 ≠ 0` (so the unconditioned correlation is nonzero while the partial one vanishes). -/
theorem markov_corr_factor (x1 x2 x3 e3 : E) (b : ℝ) (n1 : x1 ≠ 0) (n2 : x2 ≠ 0) (n3 : x3 ≠ 0)
    (hx3 : x3 = b • x2 + e3) (h1 : ⟪x1, e3⟫_ℝ = 0) (h2 : ⟪x2, e3⟫_ℝ = 0) :
    corr x1 x3 = corr x1 x2 * corr x2 x3 ∧
    (b ≠ 0 → ⟪x1, x2⟫_ℝ ≠ 0 → corr x1 x3 ≠ 0) := by
  have hx13 : ⟪x1, x3⟫_ℝ = b * ⟪x1, x2⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right, h1, add_zero]
  have hx23 : ⟪x2, x3⟫_ℝ = b * ⟪x2, x2⟫_ℝ := by
    rw [hx3, inner_add_right, inner_smul_right, h2, add_zero]
  have a1 : ‖x1‖ ≠ 0 := norm_ne_zero_iff.mpr n1
  have a2 : ‖x2‖ ≠ 0 := norm_ne_zero_iff.mpr n2
  have a3 : ‖x3‖ ≠ 0 := norm_ne_zero_iff.mpr n3
  refine ⟨?_, ?_⟩
  · unfold corr
    rw [hx13, hx23, real_inner_self_eq_norm_sq]
    field_simp
  · intro hb hne
    unfold corr
    rw [hx13]
    exact div_ne_zero (mul_ne_zero hb hne) (mul_ne_zero a1 a3)

/-- **Result 4b (AR(1) coefficient).** If `x2 = a • x1 + e2` with `⟪x1,e2⟫ = 0`, then
`⟪x1,x2⟫ = a * ⟪x1,x1⟫`. -/
theorem chain_cov12 (x1 x2 e2 : E) (a : ℝ) (hx2 : x2 = a • x1 + e2) (h : ⟪x1, e2⟫_ℝ = 0) :
    ⟪x1, x2⟫_ℝ = a * ⟪x1, x1⟫_ℝ := by
  rw [hx2, inner_add_right, inner_smul_right, h, add_zero]

end Chain

/-- Result 1 (Cluster-reweighted effective depth bounds).
For a nonempty finite sample with cluster sizes `1 ≤ m i ≤ M`, the effective
depth `N_eff = ∑ i, (m i)⁻¹` satisfies `card / M ≤ N_eff ≤ card`, with equality
`N_eff = card / M` for uniform clusters `m i = M` and `N_eff = card` when every `m i = 1`. -/
theorem neff_cluster_bounds {ι : Type*} [Fintype ι] [Nonempty ι]
    (m : ι → ℝ) (M : ℝ) (hM : 0 < M)
    (hm_lo : ∀ i, 1 ≤ m i) (hm_hi : ∀ i, m i ≤ M) :
    ((Fintype.card ι : ℝ) / M ≤ ∑ i, (m i)⁻¹) ∧
    (∑ i, (m i)⁻¹ ≤ (Fintype.card ι : ℝ)) ∧
    ((∀ i, m i = M) → ∑ i, (m i)⁻¹ = (Fintype.card ι : ℝ) / M) ∧
    ((∀ i, m i = 1) → ∑ i, (m i)⁻¹ = (Fintype.card ι : ℝ)) := by
  have h1 : (Fintype.card ι : ℝ) / M ≤ ∑ i, (m i)⁻¹ := by
    have hsum : ∑ _i : ι, M⁻¹ ≤ ∑ i, (m i)⁻¹ := by
      apply Finset.sum_le_sum
      intro i _
      have hmi : 0 < m i := lt_of_lt_of_le zero_lt_one (hm_lo i)
      exact (inv_le_inv₀ hM hmi).mpr (hm_hi i)
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← div_eq_mul_inv] at hsum
    exact hsum
  have h2 : ∑ i, (m i)⁻¹ ≤ (Fintype.card ι : ℝ) := by
    have hsum : ∑ i, (m i)⁻¹ ≤ ∑ _i : ι, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro i _
      exact inv_le_one_of_one_le₀ (hm_lo i)
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one] at hsum
    exact hsum
  have h3 : (∀ i, m i = M) → ∑ i, (m i)⁻¹ = (Fintype.card ι : ℝ) / M := by
    intro hunif
    simp_rw [hunif]
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, div_eq_mul_inv]
  have h4 : (∀ i, m i = 1) → ∑ i, (m i)⁻¹ = (Fintype.card ι : ℝ) := by
    intro hone
    simp_rw [hone]
    simp
  exact ⟨h1, h2, h3, h4⟩

/-- **Result 5 (2x2 correlation matrix inverse and Schur complement).**
For `r² < 1`, with `Σ = [[1, r], [r, 1]]` and `Θ = (1 - r²)⁻¹ • [[1, -r], [-r, 1]]`:
`Σ * Θ = 1`, `Θ * Σ = 1`, `Σ⁻¹ = Θ`; `Θ₁₁ = (Σ₁₁ - Σ₁₂ Σ₂₂⁻¹ Σ₂₁)⁻¹` (Schur complement);
`Θ₁₂ / Θ₁₁ = -r`; and `1 ≤ Θ₁₁`. -/
theorem schur_precision_id (r : ℝ) (hr : r ^ 2 < 1) :
    let S : Matrix (Fin 2) (Fin 2) ℝ := !![1, r; r, 1]
    let Θ : Matrix (Fin 2) (Fin 2) ℝ := (1 - r ^ 2)⁻¹ • !![1, -r; -r, 1]
    S * Θ = 1 ∧ Θ * S = 1 ∧ S⁻¹ = Θ ∧
    Θ 0 0 = (S 0 0 - S 0 1 * (S 1 1)⁻¹ * S 1 0)⁻¹ ∧
    Θ 0 1 / Θ 0 0 = -r ∧ 1 ≤ Θ 0 0 := by
  intro S Θ
  have hd : 0 < 1 - r ^ 2 := by linarith
  have hd_ne : 1 - r ^ 2 ≠ 0 := ne_of_gt hd
  have h1 : S * Θ = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [S, Θ, Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring
  have h2 : Θ * S = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [S, Θ, Matrix.mul_apply, Fin.sum_univ_two] <;> field_simp <;> ring
  refine ⟨h1, h2, Matrix.inv_eq_right_inv h1, ?_, ?_, ?_⟩
  · simp [S, Θ]
    ring
  · simp [Θ]
    field_simp
  · simp [Θ]
    rw [one_le_inv₀ hd]
    nlinarith [sq_nonneg r]

/-- **Result 6 (arithmetic on the asymptotic variance formula).**
The formula `v(ρ, N) = (1 - ρ²)² / N` is the leading large-`N` variance of the sample
correlation of `N` i.i.d. bivariate normal pairs (Pearson & Filon 1898; exact distribution:
Fisher 1915); it is taken as
given here.  For `ρ² < 1`, `0 < N₁ < N₂`, `ε > 0`: `v(ρ,N₁) > 0`, `v(ρ,N₂) < v(ρ,N₁)`, and
`v(ρ,N₁) ≤ ε ↔ (1 - ρ²)² / ε ≤ N₁`. -/
theorem asym_corr_variance_props (r N1 N2 eps : ℝ)
    (hr : r ^ 2 < 1) (hN1 : 0 < N1) (_hN2 : 0 < N2) (h12 : N1 < N2) (heps : 0 < eps) :
    (0 < (1 - r ^ 2) ^ 2 / N1) ∧
    ((1 - r ^ 2) ^ 2 / N2 < (1 - r ^ 2) ^ 2 / N1) ∧
    ((1 - r ^ 2) ^ 2 / N1 ≤ eps ↔ (1 - r ^ 2) ^ 2 / eps ≤ N1) := by
  have hnum : 0 < (1 - r ^ 2) ^ 2 := sq_pos_of_pos (by linarith)
  refine ⟨div_pos hnum hN1, div_lt_div_of_pos_left hnum hN1 h12, ?_⟩
  rw [div_le_iff₀ hN1, div_le_iff₀ heps]
  constructor <;> intro h <;> linarith

/-- **Result 7 (ad hoc counting model of transitive false positives; arithmetic).**
Model (not from the literature): a ranked list has `T > 0` true contacts and `F_0 ≥ 0`
background false positives; `F_tr > 0` indirect (transitive) pairs are added to the list as
false positives.  Then `PPV = T / (T + F_0 + F_tr) < T / (T + F_0)` and
`(T / (T + F_0)) / (T / (T + F_0 + F_tr)) = 1 + F_tr / (T + F_0)`. -/
theorem transitive_ppv_drop (T F0 Ftr : ℝ)
    (hT : 0 < T) (hF0 : 0 ≤ F0) (hFtr : 0 < Ftr) :
    (T / (T + F0 + Ftr) < T / (T + F0)) ∧
    ((T / (T + F0)) / (T / (T + F0 + Ftr)) = 1 + Ftr / (T + F0)) := by
  have hd1 : 0 < T + F0 := by linarith
  have hd2 : 0 < T + F0 + Ftr := by linarith
  refine ⟨div_lt_div_of_pos_left hT hd1 (by linarith), ?_⟩
  have hT_ne : T ≠ 0 := ne_of_gt hT
  have hd1_ne : T + F0 ≠ 0 := ne_of_gt hd1
  have hd2_ne : T + F0 + Ftr ≠ 0 := ne_of_gt hd2
  field_simp [hT_ne, hd1_ne, hd2_ne]

end Formal.Stats.MSACovariation
