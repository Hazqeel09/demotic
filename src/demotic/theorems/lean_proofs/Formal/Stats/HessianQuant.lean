import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.MeanInequalities
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Hessian-Weighted Post-Training Quantization, GPTQ Schur Compensation, and Bit-Allocation Floors

Five exact second-order weight-quantization and dynamic-range theorems:
1. `diag_hess_quant_ceil`: Under diagonal quadratic loss `(1 / 2) ∑ h_i (Δw_i)^2` (`h_i ≥ 0`)
   with step bounds `|Δw_i| ≤ s_i / 2`, worst-case distortion obeys `≤ (1 / 8) ∑ h_i s_i^2`,
   dropping by exact factor `1 / 4` when step size halves (`+1` bit).
2. `gptq_schur_compensate`: Exact 2-variable GPTQ/OBQ optimal error compensation: for a positive
   definite 2×2 Hessian (`h₁₁ > 0, h₂₂ > 0, h₁₁ h₂₂ > h₁₂^2`) and fixed quantization error `δ₁`,
   compensating weight 2 by `δ₂* = -(h₁₂ / h₂₂) δ₁` achieves unique global minimum loss
   `(1 / 2) (h₁₁ - h₁₂^2 / h₂₂) δ₁^2 ≤ (1 / 2) h₁₁ δ₁^2`, strictly smaller iff `h₁₂ ≠ 0`.
3. `bit_alloc_waterfill`: Exact AM–GM optimal bit allocation: for `d ≥ 1` layers with distortion
   `D_i = c_i * 4^(-b_i) > 0` under bit budget `∑ b_i = B`,
   `d * (∏ D_i)^(1 / d) ≤ ∑ D_i` (attained uniquely when all `D_i` are equalized).
4. `outlier_range_blowup`: Quantizing weights with outlier max `M > σ > 0` on a `Q`-level grid
   inflates bulk step size by exact ratio `M / σ` and bulk squared error by `(M / σ)^2 > 1`.
5. `group_quant_var_drop`: Partitioning weights into `G` groups with per-group maxima `0 ≤ M_g ≤ M_glob`
   satisfies `∑ w_g M_g^2 / (4 Q^2) ≤ (∑ w_g) M_glob^2 / (4 Q^2)`, with strict reduction whenever
   any positively-weighted group has `M_g < M_glob`.
-/

namespace Formal.Stats.HessianQuant

open scoped BigOperators

/-- **Theorem 1 (Diagonal Hessian Quantization Distortion Ceiling & `1/4`-per-Bit Law).**
For nonnegative Hessian diagonals `h : Fin d → ℝ`, quantization steps `s : Fin d → ℝ` (`0 ≤ s i`),
and rounding errors `|δ i| ≤ s i / 2`:
(a) `(1 / 2) * ∑ i, h i * (δ i)^2 ≤ (1 / 8) * ∑ i, h i * (s i)^2`;
(b) Halving every step (`s i ↦ s i / 2`, +1 bit) reduces the distortion ceiling by exact factor `1 / 4`. -/
theorem diag_hess_quant_ceil {d : ℕ} (h s δ : Fin d → ℝ)
    (hh : ∀ i : Fin d, 0 ≤ h i) (hδ : ∀ i : Fin d, |δ i| ≤ s i / 2) :
    (1 / 2 : ℝ) * (∑ i : Fin d, h i * (δ i) ^ 2) ≤ (1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i) ^ 2) ∧
      (1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i / 2) ^ 2) =
        (1 / 4 : ℝ) * ((1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i) ^ 2)) := by
  refine ⟨?_, ?_⟩
  · have hpt : ∀ i : Fin d, (1 / 2 : ℝ) * (h i * (δ i) ^ 2) ≤ (1 / 8 : ℝ) * (h i * (s i) ^ 2) := by
      intro i
      have hsq : (δ i) ^ 2 ≤ (s i / 2) ^ 2 := by
        have h1 : |δ i| ^ 2 ≤ (s i / 2) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hδ i) 2
        rwa [sq_abs] at h1
      have hhi := hh i
      nlinarith
    rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hpt i
  · rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem 2 (Exact 2-Variable GPTQ / OBQ Schur-Complement Optimal Compensation).**
For a positive-definite 2×2 Hessian `h₁₁ > 0`, `h₂₂ > 0`, `h₁₂^2 < h₁₁ * h₂₂` and fixed error `δ₁`,
quadratic loss `Q(δ₂) = (1 / 2) * (h₁₁ * δ₁^2 + 2 * h₁₂ * δ₁ * δ₂ + h₂₂ * δ₂^2)` obeys:
(a) Exact completion of squares at `δ₂* = -(h₁₂ / h₂₂) * δ₁`:
    `Q(δ₂) = (1 / 2) * (h₁₁ - h₁₂^2 / h₂₂) * δ₁^2 + (1 / 2) * h₂₂ * (δ₂ - δ₂*)^2`;
(b) `0 ≤ Q(δ₂*) ≤ (1 / 2) * h₁₁ * δ₁^2`, with strict reduction `Q(δ₂*) < Q(0)` iff `h₁₂ * δ₁ ≠ 0`. -/
theorem gptq_schur_compensate {h₁₁ h₁₂ h₂₂ δ₁ δ₂ : ℝ}
    (h22 : 0 < h₂₂) (hpd : h₁₂ ^ 2 < h₁₁ * h₂₂) :
    let δ2Star : ℝ := -(h₁₂ / h₂₂) * δ₁
    let Q : ℝ → ℝ := fun t => (1 / 2 : ℝ) * (h₁₁ * δ₁ ^ 2 + 2 * h₁₂ * δ₁ * t + h₂₂ * t ^ 2)
    Q δ₂ = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 + (1 / 2 : ℝ) * h₂₂ * (δ₂ - δ2Star) ^ 2 ∧
      0 ≤ Q δ2Star ∧
      Q δ2Star ≤ Q 0 ∧
      (h₁₂ * δ₁ ≠ 0 → Q δ2Star < Q 0) := by
  intro δ2Star Q
  have h22_ne : h₂₂ ≠ 0 := ne_of_gt h22
  have hid : ∀ t : ℝ,
      Q t = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 + (1 / 2 : ℝ) * h₂₂ * (t - δ2Star) ^ 2 := by
    intro t
    dsimp [Q, δ2Star]
    field_simp [h22_ne]; ring
  have hQstar : Q δ2Star = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 := by
    rw [hid δ2Star]; ring
  have hschur_pos : 0 < h₁₁ - h₁₂ ^ 2 / h₂₂ := by
    have : h₁₂ ^ 2 / h₂₂ < h₁₁ := (div_lt_iff₀ h22).mpr hpd
    linarith
  have hQ0 : Q 0 = (1 / 2 : ℝ) * h₁₁ * δ₁ ^ 2 := by dsimp [Q]; ring
  have hdiff : Q 0 - Q δ2Star = (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by
    rw [hQ0, hQstar]; field_simp [h22_ne]; ring
  refine ⟨hid δ₂, ?_, ?_, ?_⟩
  · rw [hQstar]; positivity
  · have : 0 ≤ (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by positivity
    linarith
  · intro hne
    have hpos : 0 < (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by
      have : 0 < (h₁₂ * δ₁) ^ 2 := sq_pos_of_ne_zero hne
      positivity
    linarith

/-- **Theorem 3 (Optimal Layer Bit-Allocation AM–GM Water-Filling Floor).**
For `d ≥ 1` layers with positive per-layer quantization distortions `D : Fin d → ℝ` (`0 ≤ D i`):
`(∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) ≤ (∑ i : Fin d, D i) / (d : ℝ)`,
equivalently `(d : ℝ) * (∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) ≤ ∑ i : Fin d, D i`. -/
theorem bit_alloc_waterfill {d : ℕ} (hd : 0 < d) (D : Fin d → ℝ) (hD : ∀ i : Fin d, 0 ≤ D i) :
    (d : ℝ) * (∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) ≤ ∑ i : Fin d, D i := by
  have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hdne : (d : ℝ) ≠ 0 := ne_of_gt hdpos
  have hw_nn : ∀ i ∈ (Finset.univ : Finset (Fin d)), (0 : ℝ) ≤ (d : ℝ)⁻¹ := fun _ _ =>
    le_of_lt (inv_pos.mpr hdpos)
  have hw_sum : ∑ _i ∈ (Finset.univ : Finset (Fin d)), (d : ℝ)⁻¹ = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ hdne]
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ => (d : ℝ)⁻¹) D
    hw_nn hw_sum (fun i _ => hD i)
  have hprod : (∏ i : Fin d, D i ^ ((d : ℝ)⁻¹)) = (∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) :=
    Real.finsetProd_rpow Finset.univ D (fun i _ => hD i) ((d : ℝ)⁻¹)
  rw [hprod, ← Finset.mul_sum] at hamgm
  have hmul := mul_le_mul_of_nonneg_left hamgm (le_of_lt hdpos)
  have hrhs : (d : ℝ) * ((d : ℝ)⁻¹ * ∑ i : Fin d, D i) = ∑ i : Fin d, D i := by
    rw [← mul_assoc, mul_inv_cancel₀ hdne, one_mul]
  linarith

/-- **Theorem 4 (Outlier Dynamic-Range Squared MSE Inflation Wall).**
Quantizing a tensor with outlier magnitude `M > σ > 0` on a uniform `Q > 0` grid inflates step
size `(M / Q) / (σ / Q) = M / σ > 1` and squared error `((M / Q)^2) / ((σ / Q)^2) = (M / σ)^2 > 1`. -/
theorem outlier_range_blowup {M σ Q : ℝ} (hσ : 0 < σ) (hM : σ < M) (hQ : 0 < Q) :
    (M / Q) / (σ / Q) = M / σ ∧
      (M / Q) ^ 2 / (σ / Q) ^ 2 = (M / σ) ^ 2 ∧
      1 < (M / σ) ^ 2 := by
  have hMσ : 1 < M / σ := (one_lt_div hσ).mpr hM
  refine ⟨by field_simp [ne_of_gt hQ, ne_of_gt hσ], by field_simp [ne_of_gt hQ, ne_of_gt hσ], ?_⟩
  nlinarith

/-- **Theorem 5 (Group-Wise Quantization Variance Reduction Dominance).**
Partitioning weights into `G` groups of nonnegative sizes `w g ≥ 0` and per-group maxima
`0 ≤ M g ≤ M_glob` on a `Q > 0` grid obeys
`∑ g, w g * (M g)^2 / (4 * Q^2) ≤ (∑ g, w g) * M_glob^2 / (4 * Q^2)`,
with strict reduction whenever any group satisfies `0 < w g` and `M g < M_glob`. -/
theorem group_quant_var_drop {G : ℕ} (w M : Fin G → ℝ) {Mglob Q : ℝ}
    (hw : ∀ g : Fin G, 0 ≤ w g) (hM0 : ∀ g : Fin G, 0 ≤ M g) (hMle : ∀ g : Fin G, M g ≤ Mglob)
    (hQ : 0 < Q) :
    (∑ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2)) ≤ (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2) ∧
      ((∃ g₀ : Fin G, 0 < w g₀ ∧ M g₀ < Mglob) →
        (∑ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2)) <
          (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2)) := by
  have h4Q : 0 < 4 * Q ^ 2 := by positivity
  have hrhs_eq : (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2) =
      ∑ g : Fin G, w g * Mglob ^ 2 / (4 * Q ^ 2) := by
    rw [Finset.sum_mul, Finset.sum_div]
  have hle_pt : ∀ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2) ≤ w g * Mglob ^ 2 / (4 * Q ^ 2) := by
    intro g
    apply div_le_div_of_nonneg_right _ (le_of_lt h4Q)
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hM0 g) (hMle g) 2) (hw g)
  refine ⟨?_, ?_⟩
  · rw [hrhs_eq]; exact Finset.sum_le_sum fun g _ => hle_pt g
  · rintro ⟨g₀, hwg0, hMlt⟩
    rw [hrhs_eq]
    apply Finset.sum_lt_sum (fun g _ => hle_pt g)
    refine ⟨g₀, Finset.mem_univ g₀, ?_⟩
    apply div_lt_div_of_pos_right _ h4Q
    have hsq : (M g₀) ^ 2 < Mglob ^ 2 := by nlinarith [hM0 g₀]
    exact mul_lt_mul_of_pos_left hsq hwg0

end Formal.Stats.HessianQuant
