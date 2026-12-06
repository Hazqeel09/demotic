import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# MSA Covariation, Partial Correlation, and Precision-Matrix Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for sequence-cluster reweighting
effective depth, three-node Markov transitive correlation vs. zero partial
correlation, 2x2 Schur-complement precision matrices, finite-sample correlation
variance floors, and transitive false-positive PPV decay.
-/

namespace Formal.Stats.MSACovariation

open scoped BigOperators

/-- Theorem 1 (Cluster-Reweighted Effective Depth Bounds):
For a nonempty finite sample with cluster sizes `1 ≤ m i ≤ M`, the effective
depth `N_eff = ∑ i, (m i)⁻¹` satisfies `card / M ≤ N_eff ≤ card`, with exact
equality `N_eff = card / M` for uniform clusters `m i = M`. -/
theorem neff_cluster_bounds {ι : Type*} [Fintype ι] [Nonempty ι]
    (m : ι → ℝ) (M : ℝ) (hM : 0 < M)
    (hm_lo : ∀ i, 1 ≤ m i) (hm_hi : ∀ i, m i ≤ M) :
    ((Fintype.card ι : ℝ) / M ≤ ∑ i, (m i)⁻¹) ∧
    (∑ i, (m i)⁻¹ ≤ (Fintype.card ι : ℝ)) ∧
    ((∀ i, m i = M) → ∑ i, (m i)⁻¹ = (Fintype.card ι : ℝ) / M) := by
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
  exact ⟨h1, h2, h3⟩

/-- Theorem 2 (Three-Node Markov Transitivity vs. Zero Partial Correlation):
In a three-node chain with `ρ₁₃ = ρ₁₂ * ρ₂₃` and `|ρ₁₂|, |ρ₂₃| < 1`, the partial
correlation `ρ₁₃|₂` vanishes identically even though the marginal correlation
`|ρ₁₃| = |ρ₁₂| * |ρ₂₃|` is strictly positive whenever `ρ₁₂ ≠ 0` and `ρ₂₃ ≠ 0`. -/
theorem markov_partial_zero (r12 r23 : ℝ)
    (h12 : r12 ^ 2 < 1) (h23 : r23 ^ 2 < 1) :
    let r13 := r12 * r23
    (r13 - r12 * r23) / Real.sqrt ((1 - r12 ^ 2) * (1 - r23 ^ 2)) = 0 ∧
    (r12 ≠ 0 → r23 ≠ 0 → 0 < |r13|) ∧
    0 < Real.sqrt ((1 - r12 ^ 2) * (1 - r23 ^ 2)) := by
  dsimp only
  have hden : 0 < (1 - r12 ^ 2) * (1 - r23 ^ 2) := mul_pos (by linarith) (by linarith)
  refine ⟨by simp, ?_, Real.sqrt_pos.mpr hden⟩
  intro hn1 hn2
  rw [abs_mul]
  exact mul_pos (abs_pos.mpr hn1) (abs_pos.mpr hn2)

/-- Theorem 3 (2x2 Schur-Complement Precision Matrix Identity):
For correlation `ρ` with `ρ^2 < 1`, the exact precision entries
`θ₁₁ = 1 / (1 - ρ^2)` and `θ₁₂ = -ρ / (1 - ρ^2)` invert `[[1, ρ], [ρ, 1]]`,
recover `-ρ` upon normalization, and inflate diagonal variance by `θ₁₁ ≥ 1`. -/
theorem schur_precision_id (r : ℝ) (hr : r ^ 2 < 1) :
    let t11 := 1 / (1 - r ^ 2)
    let t12 := -r / (1 - r ^ 2)
    (t11 * 1 + t12 * r = 1) ∧
    (t11 * r + t12 * 1 = 0) ∧
    (t12 / t11 = -r) ∧
    (1 ≤ t11) := by
  dsimp only
  have hd : 0 < 1 - r ^ 2 := by linarith
  have hd_ne : 1 - r ^ 2 ≠ 0 := ne_of_gt hd
  refine ⟨?_, ?_, ?_, ?_⟩
  · field_simp [hd_ne]
    ring
  · field_simp [hd_ne]
    ring
  · field_simp [hd_ne]
  · rw [le_div_iff₀ hd]
    nlinarith [sq_nonneg r]

/-- Theorem 4 (Finite-Sample Correlation Variance Floor):
The asymptotic sampling variance `v(ρ, N) = (1 - ρ^2)^2 / N` is strictly
positive for `|ρ| < 1, N > 0`, strictly decreases with larger effective depth `N`,
and enforces `v ≤ ε ↔ (1 - ρ^2)^2 / ε ≤ N`. -/
theorem corr_variance_floor (r N1 N2 eps : ℝ)
    (hr : r ^ 2 < 1) (hN1 : 0 < N1) (_hN2 : 0 < N2) (h12 : N1 < N2) (heps : 0 < eps) :
    (0 < (1 - r ^ 2) ^ 2 / N1) ∧
    ((1 - r ^ 2) ^ 2 / N2 < (1 - r ^ 2) ^ 2 / N1) ∧
    ((1 - r ^ 2) ^ 2 / N1 ≤ eps ↔ (1 - r ^ 2) ^ 2 / eps ≤ N1) := by
  have hnum : 0 < (1 - r ^ 2) ^ 2 := sq_pos_of_pos (by linarith)
  refine ⟨div_pos hnum hN1, div_lt_div_of_pos_left hnum hN1 h12, ?_⟩
  rw [div_le_iff₀ hN1, div_le_iff₀ heps]
  constructor <;> intro h <;> linarith

/-- Theorem 5 (Transitive False-Positive Contact PPV Decay):
Adding `F_trans > 0` indirect transitive couplings to `T > 0` true contacts and
`F_0 ≥ 0` background false positives strictly lowers positive predictive value
with exact reciprocal ratio `PPV_direct / PPV_full = 1 + F_trans / (T + F_0)`. -/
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
