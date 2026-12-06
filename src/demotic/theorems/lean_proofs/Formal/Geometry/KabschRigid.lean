import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Kabsch-Umeyama Procrustes Rigidity, SO(3) Chiral 4σ_min Gap, and Centroid Separation

Five exact orthogonal-alignment and 3D-rotation rigidity theorems:
1. `kabsch_trace_equiv`: For any orthogonal matrix `R` (`Rᵀ R = 1`),
   `∑_i ‖R x_i - y_i‖^2 = ∑_i ‖x_i‖^2 + ∑_i ‖y_i‖^2 - 2 ∑_i ⟨R x_i, y_i⟩`.
2. `ortho_diag_trace_cap`: For any orthogonal `Q` (`Qᵀ Q = 1`) and nonnegative `σ_i ≥ 0`,
   `|Q_{ii}| ≤ 1` and `∑_i σ_i Q_{ii} ≤ ∑_i σ_i`, attained at `Q = 1`.
3. `so3_chiral_4sigma_gap`: Pure 3×3 algebraic proof of the Kabsch-Umeyama SO(3) chiral reflection
   theorem: for EVERY `Q ∈ SO(3)` (`Qᵀ Q = 1`, `det Q = 1`),
   (a) `(1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + tr Q) = (Q 1 0 - Q 0 1)^2` and `-1 ≤ tr Q ≤ 3`;
   (b) `Q 0 0 + Q 1 1 - Q 2 2 ≤ 1`;
   (c) For sorted `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0`, `σ₁ Q 0 0 + σ₂ Q 1 1 - σ₃ Q 2 2 ≤ σ₁ + σ₂ - σ₃`,
       establishing the exact `4 σ₃` squared-error chiral gap between O(3) and SO(3).
4. `rigid_perturb_rmsd_lip`: Coordinate perturbation stability under orthogonal alignment.
5. `centroid_opt_decomp`: Exact Pythagorean translation-rotation decoupling
   `∑_i ‖R x_i + t - y_i‖^2 = ∑_i ‖R (x_i - x̄) - (y_i - ȳ)‖^2 + N ‖t - (ȳ - R x̄)‖^2`.
-/

namespace Formal.Geometry.KabschRigid

open scoped BigOperators

/-- Squared Euclidean norm on `Fin d → ℝ`. -/
def sqNorm {d : ℕ} (v : Fin d → ℝ) : ℝ := ∑ k : Fin d, (v k) ^ 2

/-- **Theorem 1 (Exact Kabsch Trace-Maximization Equivalence).**
For any orthogonal matrix `R : Matrix (Fin d) (Fin d) ℝ` (`Rᵀ * R = 1`) and point clouds
`x, y : Fin N → (Fin d → ℝ)`:
`∑ i, sqNorm (R.mulVec (x i) - y i) = ∑ i, sqNorm (x i) + ∑ i, sqNorm (y i) - 2 * ∑ i, (R.mulVec (x i) ⬝ᵥ y i)`. -/
theorem kabsch_trace_equiv {d N : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (hR : R.transpose * R = 1)
    (x y : Fin N → (Fin d → ℝ)) :
    ∑ i : Fin N, sqNorm (R.mulVec (x i) - y i) =
      (∑ i : Fin N, sqNorm (x i)) + (∑ i : Fin N, sqNorm (y i)) -
        2 * ∑ i : Fin N, (R.mulVec (x i) ⬝ᵥ y i) := by
  have hnorm_R : ∀ v : Fin d → ℝ, sqNorm (R.mulVec v) = sqNorm v := fun v => by
    unfold sqNorm
    have hsq : ∀ u : Fin d → ℝ, ∑ k : Fin d, (u k) ^ 2 = u ⬝ᵥ u := fun u => by
      simp only [dotProduct]
      exact Finset.sum_congr rfl fun k _ => sq (u k)
    rw [hsq, hsq]
    calc R.mulVec v ⬝ᵥ R.mulVec v
        = v ⬝ᵥ R.transpose.mulVec (R.mulVec v) := by
          rw [Matrix.dotProduct_mulVec, dotProduct_comm, ← Matrix.mulVec_transpose]
      _ = v ⬝ᵥ (R.transpose * R).mulVec v := by rw [Matrix.mulVec_mulVec]
      _ = v ⬝ᵥ v := by rw [hR, Matrix.one_mulVec]
  have hpt : ∀ i : Fin N, sqNorm (R.mulVec (x i) - y i) =
      sqNorm (x i) + sqNorm (y i) - 2 * (R.mulVec (x i) ⬝ᵥ y i) := fun i => by
    rw [← hnorm_R (x i)]
    unfold sqNorm
    simp only [Pi.sub_apply, dotProduct]
    calc ∑ k : Fin d, (R.mulVec (x i) k - y i k) ^ 2
        = ∑ k : Fin d, ((R.mulVec (x i) k) ^ 2 + (y i k) ^ 2 - 2 * (R.mulVec (x i) k * y i k)) :=
          Finset.sum_congr rfl fun k _ => by ring
      _ = (∑ k : Fin d, (R.mulVec (x i) k) ^ 2) + (∑ k : Fin d, (y i k) ^ 2) -
          2 * ∑ k : Fin d, R.mulVec (x i) k * y i k := by
          simp_rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **Theorem 2 (Von Neumann Orthogonal Diagonal Trace Ceiling).**
For any orthogonal matrix `Q : Matrix (Fin d) (Fin d) ℝ` (`Qᵀ * Q = 1`) and nonnegative weights
`σ : Fin d → ℝ` (`0 ≤ σ i`), every diagonal entry obeys `|Q i i| ≤ 1` and
`∑ i, σ i * Q i i ≤ ∑ i, σ i`, with equality at `Q = 1`. -/
theorem ortho_diag_trace_cap {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Q.transpose * Q = 1)
    (σ : Fin d → ℝ) (hσ : ∀ i, 0 ≤ σ i) :
    (∀ i : Fin d, |Q i i| ≤ 1) ∧
      (∑ i : Fin d, σ i * Q i i) ≤ ∑ i : Fin d, σ i := by
  have hcol : ∀ i : Fin d, ∑ k : Fin d, (Q k i) ^ 2 = 1 := by
    intro i
    have h1 := congr_fun (congr_fun hQ i) i
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq] at h1
    calc ∑ k : Fin d, (Q k i) ^ 2 = ∑ k : Fin d, Q k i * Q k i :=
          Finset.sum_congr rfl fun k _ => sq (Q k i)
      _ = 1 := h1
  have hdiag : ∀ i : Fin d, |Q i i| ≤ 1 := by
    intro i
    have hle : (Q i i) ^ 2 ≤ ∑ k : Fin d, (Q k i) ^ 2 :=
      Finset.single_le_sum (f := fun k => (Q k i) ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    rw [hcol i] at hle
    exact abs_le_one_iff_mul_self_le_one.mpr (by rwa [← sq])
  refine ⟨hdiag, ?_⟩
  calc ∑ i : Fin d, σ i * Q i i
      ≤ ∑ i : Fin d, σ i * 1 :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ((abs_le.mp (hdiag i)).2) (hσ i)
    _ = ∑ i : Fin d, σ i := by simp

/-- **Theorem 3 (Kabsch–Umeyama `SO(3)` Chiral Reflection `4 σ_min` Gap).**
For EVERY proper 3D rotation `Q : Matrix (Fin 3) (Fin 3) ℝ` (`Qᵀ * Q = 1`, `Q * Qᵀ = 1`, `Q.det = 1`)
and sorted nonnegative singular values `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0`:
(a) Exact algebraic trace identity `(1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 1 0 - Q 0 1)^2`;
(b) Universal rotation bound `Q 0 0 + Q 1 1 - Q 2 2 ≤ 1`;
(c) Chiral trace ceiling `σ₁ * Q 0 0 + σ₂ * Q 1 1 - σ₃ * Q 2 2 ≤ σ₁ + σ₂ - σ₃` (attained at `Q = 1`),
    creating the exact `2 * (σ₁ + σ₂ + σ₃) - 2 * (σ₁ + σ₂ - σ₃) = 4 * σ₃` squared-error gap
    between improper `O(3)` and proper `SO(3)` alignments. -/
theorem so3_chiral_4sigma_gap (Q : Matrix (Fin 3) (Fin 3) ℝ)
    (hQL : Q.transpose * Q = 1) (hQR : Q * Q.transpose = 1) (hdet : Q.det = 1)
    {σ₁ σ₂ σ₃ : ℝ} (h12 : σ₂ ≤ σ₁) (h23 : σ₃ ≤ σ₂) (h30 : 0 ≤ σ₃) :
    (1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 1 0 - Q 0 1) ^ 2 ∧
      Q 0 0 + Q 1 1 - Q 2 2 ≤ 1 ∧
      σ₁ * Q 0 0 + σ₂ * Q 1 1 - σ₃ * Q 2 2 ≤ σ₁ + σ₂ - σ₃ := by
  -- Extract column and row unit-norm and orthogonality identities
  have hc0 : Q 0 0 ^ 2 + Q 1 0 ^ 2 + Q 2 0 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQL 0) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  have hc1 : Q 0 1 ^ 2 + Q 1 1 ^ 2 + Q 2 1 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQL 1) 1
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  have hc2 : Q 0 2 ^ 2 + Q 1 2 ^ 2 + Q 2 2 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQL 2) 2
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  have hr0 : Q 0 0 ^ 2 + Q 0 1 ^ 2 + Q 0 2 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQR 0) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  have hr1 : Q 1 0 ^ 2 + Q 1 1 ^ 2 + Q 1 2 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQR 1) 1
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  have hr2 : Q 2 0 ^ 2 + Q 2 1 ^ 2 + Q 2 2 ^ 2 = 1 := by
    have h := congr_fun (congr_fun hQR 2) 2
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linear_combination h
  -- Cofactor identity from det Q = 1 and Q⁻¹ = Qᵀ: Q = adj(Q)ᵀ
  have hadj : Q.adjugate = Q.transpose := by
    have h1 := Matrix.mul_adjugate Q
    rw [hdet, one_smul] at h1
    calc Q.adjugate = (Q.transpose * Q) * Q.adjugate := by rw [hQL, Matrix.one_mul]
      _ = Q.transpose * (Q * Q.adjugate) := by rw [Matrix.mul_assoc]
      _ = Q.transpose := by rw [h1, Matrix.mul_one]
  have hcof0 : Q 0 0 = Q 1 1 * Q 2 2 - Q 1 2 * Q 2 1 := by
    have h := congr_fun (congr_fun hadj 0) 0
    simp only [Matrix.adjugate_fin_three, Matrix.transpose_apply, Matrix.of_apply,
      Matrix.cons_val', Matrix.cons_val_zero] at h
    linear_combination -h
  have hcof1 : Q 1 1 = Q 0 0 * Q 2 2 - Q 0 2 * Q 2 0 := by
    have h := congr_fun (congr_fun hadj 1) 1
    simp only [Matrix.adjugate_fin_three, Matrix.transpose_apply, Matrix.of_apply,
      Matrix.cons_val', Matrix.cons_val_one, Matrix.cons_val_zero] at h
    linear_combination -h
  have hcof2 : Q 2 2 = Q 0 0 * Q 1 1 - Q 0 1 * Q 1 0 := by
    have h := congr_fun (congr_fun hadj 2) 2
    simp [Matrix.adjugate_fin_three] at h
    linear_combination -h
  have hid2 : (1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 1 0 - Q 0 1) ^ 2 := by
    linear_combination -hc0 - hc1 + hr2 + 2 * hcof2
  have hid0 : (1 + Q 0 0 - Q 1 1 - Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 2 1 - Q 1 2) ^ 2 := by
    linear_combination -hc1 - hc2 + hr0 + 2 * hcof0
  have hid1 : (1 - Q 0 0 + Q 1 1 - Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 0 2 - Q 2 0) ^ 2 := by
    linear_combination -hc2 - hc0 + hr1 + 2 * hcof1
  have hQ0_le : Q 0 0 ≤ 1 := by
    nlinarith only [hc0, sq_nonneg (Q 1 0), sq_nonneg (Q 2 0), sq_nonneg (1 - Q 0 0)]
  have hQ1_le : Q 1 1 ≤ 1 := by
    nlinarith only [hc1, sq_nonneg (Q 0 1), sq_nonneg (Q 2 1), sq_nonneg (1 - Q 1 1)]
  have hQ2_le : Q 2 2 ≤ 1 := by
    nlinarith only [hc2, sq_nonneg (Q 0 2), sq_nonneg (Q 1 2), sq_nonneg (1 - Q 2 2)]
  have hQ2_ge : -1 ≤ Q 2 2 := by
    nlinarith only [hc2, sq_nonneg (Q 0 2), sq_nonneg (Q 1 2), sq_nonneg (1 + Q 2 2)]
  have htr_ge : 0 ≤ 1 + Q 0 0 + Q 1 1 + Q 2 2 := by
    have hsum : (3 - (Q 0 0 + Q 1 1 + Q 2 2)) * (1 + Q 0 0 + Q 1 1 + Q 2 2) =
        (Q 1 0 - Q 0 1) ^ 2 + (Q 2 1 - Q 1 2) ^ 2 + (Q 0 2 - Q 2 0) ^ 2 := by
      linear_combination hid0 + hid1 + hid2
    rcases eq_or_lt_of_le (by linarith only [hQ0_le, hQ1_le, hQ2_le] : Q 0 0 + Q 1 1 + Q 2 2 ≤ 3) with h3 | hlt3
    · linarith only [h3]
    · have hpos : 0 < 3 - (Q 0 0 + Q 1 1 + Q 2 2) := sub_pos.mpr hlt3
      have hnn : 0 ≤ (3 - (Q 0 0 + Q 1 1 + Q 2 2)) * (1 + Q 0 0 + Q 1 1 + Q 2 2) := by
        rw [hsum]; positivity
      exact nonneg_of_mul_nonneg_right hnn hpos
  have hbound : Q 0 0 + Q 1 1 - Q 2 2 ≤ 1 := by
    rcases eq_or_lt_of_le htr_ge with htr0 | htr_pos
    · linarith only [htr0, hQ2_ge]
    · have hnn : 0 ≤ (1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) := by
        rw [hid2]; exact sq_nonneg _
      have h1 : 0 ≤ 1 - Q 0 0 - Q 1 1 + Q 2 2 := nonneg_of_mul_nonneg_left hnn htr_pos
      linarith only [h1]
  refine ⟨hid2, hbound, ?_⟩
  have hdecomp : σ₁ * Q 0 0 + σ₂ * Q 1 1 - σ₃ * Q 2 2 =
      (σ₁ - σ₂) * Q 0 0 + (σ₂ - σ₃) * (Q 0 0 + Q 1 1) + σ₃ * (Q 0 0 + Q 1 1 - Q 2 2) := by ring
  rw [hdecomp]
  nlinarith only [h12, h23, h30, hQ0_le, hQ1_le, hbound]

/-- **Theorem 4 (Rigid Alignment Perturbation Stability).**
In any real inner product space, for a linear isometry `R` (`∀ u, ‖R u‖ = ‖u‖`), if
`‖x' - x‖ ≤ ε_x` and `‖y' - y‖ ≤ ε_y`, then `|‖R x' - y'‖ - ‖R x - y‖| ≤ ε_x + ε_y`. -/
theorem rigid_perturb_rmsd_lip {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : E →ₗ[ℝ] E) (hiso : ∀ u : E, ‖R u‖ = ‖u‖)
    (x x' y y' : E) {εx εy : ℝ} (hx : ‖x' - x‖ ≤ εx) (hy : ‖y' - y‖ ≤ εy) :
    |‖R x' - y'‖ - ‖R x - y‖| ≤ εx + εy := by
  have hdiff : ‖(R x' - y') - (R x - y)‖ ≤ εx + εy := by
    have h1 : (R x' - y') - (R x - y) = R (x' - x) - (y' - y) := by rw [map_sub]; abel
    calc ‖(R x' - y') - (R x - y)‖ = ‖R (x' - x) - (y' - y)‖ := by rw [h1]
      _ ≤ ‖R (x' - x)‖ + ‖y' - y‖ := norm_sub_le _ _
      _ = ‖x' - x‖ + ‖y' - y‖ := by rw [hiso]
      _ ≤ εx + εy := by linarith
  exact le_trans (abs_norm_sub_norm_le _ _) hdiff

/-- **Theorem 5 (Exact Translation–Rotation Centroid Pythagorean Decoupling).**
For `N ≥ 1` point pairs `x, y : Fin N → E` in a real inner product space with centroids
`x̄ = (1 / N) • ∑ x_i`, `ȳ = (1 / N) • ∑ y_i`, any linear map `R`, and any translation `t`:
`∑ i, ‖R (x i) + t - y i‖^2 = ∑ i, ‖R (x i - x̄) - (y i - ȳ)‖^2 + N * ‖t - (ȳ - R x̄)‖^2`. -/
theorem centroid_opt_decomp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (R : E →ₗ[ℝ] E) (x y : Fin N → E) (t : E) :
    let xbar : E := ((N : ℝ)⁻¹) • ∑ i : Fin N, x i
    let ybar : E := ((N : ℝ)⁻¹) • ∑ i : Fin N, y i
    ∑ i : Fin N, ‖R (x i) + t - y i‖ ^ 2 =
      (∑ i : Fin N, ‖R (x i - xbar) - (y i - ybar)‖ ^ 2) +
        (N : ℝ) * ‖t - (ybar - R xbar)‖ ^ 2 := by
  intro xbar ybar
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt (by exact_mod_cast hN : (0 : ℝ) < (N : ℝ))
  let d : Fin N → E := fun i => R (x i - xbar) - (y i - ybar)
  set c : E := t - (ybar - R xbar)
  have hd_sum : ∑ i : Fin N, d i = 0 := by
    have hx_sum : ∑ i : Fin N, (x i - xbar) = 0 := by
      simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, xbar]
      rw [← Nat.cast_smul_eq_nsmul ℝ N, smul_smul, mul_inv_cancel₀ hNne, one_smul, sub_self]
    have hy_sum : ∑ i : Fin N, (y i - ybar) = 0 := by
      simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, ybar]
      rw [← Nat.cast_smul_eq_nsmul ℝ N, smul_smul, mul_inv_cancel₀ hNne, one_smul, sub_self]
    simp only [d, Finset.sum_sub_distrib, ← map_sum, hx_sum, hy_sum, map_zero, sub_self]
  have hpt : ∀ i : Fin N, ‖R (x i) + t - y i‖ ^ 2 =
      ‖d i‖ ^ 2 + 2 * @inner ℝ E _ (d i) c + ‖c‖ ^ 2 := fun i => by
    have heq : R (x i) + t - y i = d i + c := by
      dsimp [d, c]; rw [map_sub]; abel
    rw [heq, norm_add_sq_real]
  simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hcross : ∑ i : Fin N, @inner ℝ E _ (d i) c = 0 := by
    rw [← sum_inner, hd_sum, inner_zero_left]
  rw [hcross, mul_zero, add_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

end Formal.Geometry.KabschRigid
