import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Kabsch-Umeyama Procrustes alignment: trace form, `O(3)` vs `SO(3)` optima, centroid separation

Results (textbook material, Kabsch 1976/1978 and Umeyama 1991; see `results/kabsch-procrustes-rigidity`):
1. `kabsch_trace_equiv`: for orthogonal `R` (`Rᵀ R = 1`),
   `∑ᵢ ‖R xᵢ - yᵢ‖² = ∑ᵢ ‖xᵢ‖² + ∑ᵢ ‖yᵢ‖² - 2 ∑ᵢ ⟨R xᵢ, yᵢ⟩`.
2. `ortho_diag_trace_cap`: for orthogonal `Q` and `σᵢ ≥ 0`, `|Qᵢᵢ| ≤ 1` and `∑ σᵢ Qᵢᵢ ≤ ∑ σᵢ`
   (attained at `Q = 1`: `ortho_diag_trace_attained`).
3. `so3_chiral_trace_cap`: for every `Q ∈ SO(3)`, the identity
   `(1 - Q₀₀ - Q₁₁ + Q₂₂)(1 + tr Q) = (Q₁₀ - Q₀₁)²`, the bound `Q₀₀ + Q₁₁ - Q₂₂ ≤ 1`, and for
   `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0` the cap `σ₁ Q₀₀ + σ₂ Q₁₁ - σ₃ Q₂₂ ≤ σ₁ + σ₂ - σ₃` (attained at `Q = 1`:
   `so3_chiral_trace_cap_attained`).  This is a lemma, not yet the gap statement.
4. `rigid_perturb_rmsd_lip`: perturbation stability of the aligned distance for a linear isometry.
5. `centroid_opt_decomp`: `∑ ‖R xᵢ + t - yᵢ‖² = ∑ ‖R (xᵢ - x̄) - (yᵢ - ȳ)‖² + N ‖t - (ȳ - R x̄)‖²`.
6. `kabsch_so3_o3_trace_gap` / `kabsch_so3_o3_sqerr_gap`: for `A = ∑ xᵢ yᵢᵀ = U diag(σ) Vᵀ` with
   `det U det V = -1`, the maxima of `tr (R A)` over `O(3)` and `SO(3)` are `σ₁+σ₂+σ₃` and
   `σ₁+σ₂-σ₃`, both attained, so they differ by exactly `2 σ₃` (squared error: `4 σ₃`).
   The SVD of `A` is a hypothesis.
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

/-- **Theorem 3 (`SO(3)` chiral trace cap; lemma behind the `O(3)`/`SO(3)` gap `kabsch_so3_o3_trace_gap`).**
For EVERY proper 3D rotation `Q : Matrix (Fin 3) (Fin 3) ℝ` (`Qᵀ * Q = 1`, `Q * Qᵀ = 1`, `Q.det = 1`)
and sorted nonnegative singular values `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0`:
(a) Exact algebraic trace identity `(1 - Q 0 0 - Q 1 1 + Q 2 2) * (1 + Q 0 0 + Q 1 1 + Q 2 2) = (Q 1 0 - Q 0 1)^2`;
(b) Universal rotation bound `Q 0 0 + Q 1 1 - Q 2 2 ≤ 1`;
(c) Chiral trace cap `σ₁ * Q 0 0 + σ₂ * Q 1 1 - σ₃ * Q 2 2 ≤ σ₁ + σ₂ - σ₃`; it is attained at
    `Q = 1` (`so3_chiral_trace_cap_attained`).  The `O(3)` versus `SO(3)` comparison itself is
    `kabsch_so3_o3_trace_gap`. -/
theorem so3_chiral_trace_cap (Q : Matrix (Fin 3) (Fin 3) ℝ)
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

/-- The cap of Theorem 2 is attained at `Q = 1`. -/
theorem ortho_diag_trace_attained {d : ℕ} (σ : Fin d → ℝ) :
    (1 : Matrix (Fin d) (Fin d) ℝ).transpose * (1 : Matrix (Fin d) (Fin d) ℝ) = 1 ∧
      ∑ i : Fin d, σ i * (1 : Matrix (Fin d) (Fin d) ℝ) i i = ∑ i : Fin d, σ i := by
  refine ⟨by simp, ?_⟩
  simp

/-- The cap of Theorem 3(c) is attained at `Q = 1` (a proper rotation). -/
theorem so3_chiral_trace_cap_attained (σ₁ σ₂ σ₃ : ℝ) :
    (1 : Matrix (Fin 3) (Fin 3) ℝ).transpose * (1 : Matrix (Fin 3) (Fin 3) ℝ) = 1 ∧
      (1 : Matrix (Fin 3) (Fin 3) ℝ).det = 1 ∧
      σ₁ * (1 : Matrix (Fin 3) (Fin 3) ℝ) 0 0 + σ₂ * (1 : Matrix (Fin 3) (Fin 3) ℝ) 1 1 -
          σ₃ * (1 : Matrix (Fin 3) (Fin 3) ℝ) 2 2 = σ₁ + σ₂ - σ₃ := by
  refine ⟨by simp, by simp, ?_⟩
  simp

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


/-! ### Optimal objectives over `O(3)` and `SO(3)`: the `2 σ₃` trace gap (Kabsch 1976/1978, Umeyama 1991)

Let `A = ∑ᵢ xᵢ yᵢᵀ = U diag(σ₁, σ₂, σ₃) Vᵀ` be a singular value decomposition with `U, V`
orthogonal.  For any matrix `R`, `∑ᵢ ⟨R xᵢ, yᵢ⟩ = tr (R A)`.  The singular value decomposition
is taken as a hypothesis (it is not constructed here). -/

/-- The diagonal reflection `diag(1, 1, -1)`. -/
def Dz : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![1, 1, -1]

/-- The diagonal matrix of singular values. -/
def Sig (σ₁ σ₂ σ₃ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![σ₁, σ₂, σ₃]

lemma Dz_mul_self : Dz * Dz = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Dz, Matrix.mul_apply, Matrix.diagonal, Fin.sum_univ_three]

lemma Dz_transpose : Dz.transpose = Dz := by
  simp [Dz]

lemma Dz_det : Dz.det = -1 := by
  simp [Dz, Matrix.det_diagonal, Fin.prod_univ_three]

lemma trace_Sig_mul (σ₁ σ₂ σ₃ : ℝ) (Q : Matrix (Fin 3) (Fin 3) ℝ) :
    (Sig σ₁ σ₂ σ₃ * Q).trace = σ₁ * Q 0 0 + σ₂ * Q 1 1 + σ₃ * Q 2 2 := by
  simp [Sig, Matrix.trace, Matrix.diagonal_mul, Fin.sum_univ_three]

lemma trace_Sig (σ₁ σ₂ σ₃ : ℝ) : (Sig σ₁ σ₂ σ₃).trace = σ₁ + σ₂ + σ₃ := by
  simp [Sig, Matrix.trace, Fin.sum_univ_three]

lemma trace_Dz_Sig (σ₁ σ₂ σ₃ : ℝ) : (Dz * Sig σ₁ σ₂ σ₃).trace = σ₁ + σ₂ - σ₃ := by
  simp [Sig, Dz, Matrix.trace, Fin.sum_univ_three, Matrix.diagonal_mul]
  ring

/-- Orthogonality of the left factor implies orthogonality of the right factor. -/
lemma orth_comm {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (h : Q.transpose * Q = 1) :
    Q * Q.transpose = 1 := mul_eq_one_comm.mp h

/-- `∑ᵢ ⟨R xᵢ, yᵢ⟩ = tr (R A)` with `A = ∑ᵢ xᵢ yᵢᵀ`. -/
lemma sum_dot_eq_trace {d N : ℕ} (R : Matrix (Fin d) (Fin d) ℝ)
    (x y : Fin N → (Fin d → ℝ)) :
    ∑ i : Fin N, (R.mulVec (x i) ⬝ᵥ y i) =
      (R * ∑ i : Fin N, Matrix.vecMulVec (x i) (y i)).trace := by
  rw [Matrix.mul_sum, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mul_vecMulVec, Matrix.trace_vecMulVec]

/-- **Theorem 6 (`O(3)` versus `SO(3)` Procrustes optima: exact `2 σ₃` trace gap, with
attainment).**  Let `A = U diag(σ₁,σ₂,σ₃) Vᵀ` with `U, V` orthogonal, `σ₁ ≥ σ₂ ≥ σ₃ ≥ 0` and
`det U * det V = -1` (for `σ₃ > 0` this is exactly `det A < 0`).  Then
(a) every orthogonal `R` has `tr (R A) ≤ σ₁ + σ₂ + σ₃`;
(b) the improper `R° = V Uᵀ` (`det R° = -1`) attains it;
(c) every proper rotation `R` (`det R = 1`) has `tr (R A) ≤ σ₁ + σ₂ - σ₃`;
(d) the proper `R* = V diag(1,1,-1) Uᵀ` attains it.
Hence the optimal traces over `O(3)` and `SO(3)` differ by exactly `2 σ₃`. -/
theorem kabsch_so3_o3_trace_gap (A U V : Matrix (Fin 3) (Fin 3) ℝ) {σ₁ σ₂ σ₃ : ℝ}
    (h12 : σ₂ ≤ σ₁) (h23 : σ₃ ≤ σ₂) (h30 : 0 ≤ σ₃)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hA : A = U * Sig σ₁ σ₂ σ₃ * V.transpose) (hdet : U.det * V.det = -1) :
    (∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 →
        (R * A).trace ≤ σ₁ + σ₂ + σ₃) ∧
      (∃ R : Matrix (Fin 3) (Fin 3) ℝ, R = V * U.transpose ∧ R.transpose * R = 1 ∧ R.det = -1 ∧
        (R * A).trace = σ₁ + σ₂ + σ₃) ∧
      (∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 → R.det = 1 →
        (R * A).trace ≤ σ₁ + σ₂ - σ₃) ∧
      (∃ R : Matrix (Fin 3) (Fin 3) ℝ, R = V * Dz * U.transpose ∧ R.transpose * R = 1 ∧ R.det = 1 ∧
        (R * A).trace = σ₁ + σ₂ - σ₃) := by
  have hUr := orth_comm hU
  have hVr := orth_comm hV
  -- tr (R A) = tr (Sig * (Vᵀ R U))
  have htr : ∀ R : Matrix (Fin 3) (Fin 3) ℝ,
      (R * A).trace = (Sig σ₁ σ₂ σ₃ * (V.transpose * R * U)).trace := by
    intro R
    rw [hA]
    have h1 : (R * (U * Sig σ₁ σ₂ σ₃ * V.transpose)).trace =
        (V.transpose * (R * (U * Sig σ₁ σ₂ σ₃))).trace := by
      rw [Matrix.trace_mul_comm (A := V.transpose)]
      simp only [Matrix.mul_assoc]
    have h2 : (Sig σ₁ σ₂ σ₃ * (V.transpose * R * U)).trace =
        (V.transpose * (R * (U * Sig σ₁ σ₂ σ₃))).trace := by
      rw [Matrix.trace_mul_comm]
      simp only [Matrix.mul_assoc]
    rw [h1, h2]
  have hQorth : ∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 →
      (V.transpose * R * U).transpose * (V.transpose * R * U) = 1 := by
    intro R hR
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc U.transpose * (R.transpose * V) * (V.transpose * R * U)
        = U.transpose * (R.transpose * (V * V.transpose) * R * U) := by
          simp only [Matrix.mul_assoc]
      _ = 1 := by
          rw [hVr, Matrix.mul_one]
          calc U.transpose * (R.transpose * R * U) = U.transpose * (1 * U) := by
                rw [hR]
            _ = 1 := by rw [Matrix.one_mul, hU]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro R hR
    rw [htr, trace_Sig_mul]
    have hcap := (ortho_diag_trace_cap (V.transpose * R * U) (hQorth R hR) ![σ₁, σ₂, σ₃]
      (by intro i; fin_cases i <;> simp <;> linarith)).2
    simp only [Fin.sum_univ_three] at hcap
    simpa using hcap
  · refine ⟨V * U.transpose, rfl, ?_, ?_, ?_⟩
    · simp only [Matrix.transpose_mul, Matrix.transpose_transpose]
      calc U * V.transpose * (V * U.transpose) = U * (V.transpose * V) * U.transpose := by
            simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hV, Matrix.mul_one, hUr]
    · rw [Matrix.det_mul, Matrix.det_transpose]; linarith
    · rw [hA]
      have h1 : (V * U.transpose * (U * Sig σ₁ σ₂ σ₃ * V.transpose)).trace =
          (Sig σ₁ σ₂ σ₃ * (V.transpose * V)).trace := by
        calc (V * U.transpose * (U * Sig σ₁ σ₂ σ₃ * V.transpose)).trace
            = (V * ((U.transpose * U) * Sig σ₁ σ₂ σ₃) * V.transpose).trace := by
              simp only [Matrix.mul_assoc]
          _ = (V.transpose * (V * ((U.transpose * U) * Sig σ₁ σ₂ σ₃))).trace := by
              rw [Matrix.trace_mul_comm (A := V * _)]
          _ = ((V.transpose * V) * ((U.transpose * U) * Sig σ₁ σ₂ σ₃)).trace := by
              simp only [Matrix.mul_assoc]
          _ = (Sig σ₁ σ₂ σ₃).trace := by rw [hV, hU, Matrix.one_mul, Matrix.one_mul]
          _ = (Sig σ₁ σ₂ σ₃ * (V.transpose * V)).trace := by rw [hV, Matrix.mul_one]
      rw [h1, hV, Matrix.mul_one, trace_Sig]
  · intro R hR hRdet
    rw [htr, trace_Sig_mul]
    have hQ := hQorth R hR
    set Q := V.transpose * R * U with hQdef
    have hQdet : Q.det = -1 := by
      rw [hQdef, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, hRdet]
      linarith
    set Q' := Q * Dz with hQ'
    have hQ'orth : Q'.transpose * Q' = 1 := by
      rw [hQ', Matrix.transpose_mul, Dz_transpose]
      calc Dz * Q.transpose * (Q * Dz) = Dz * (Q.transpose * Q) * Dz := by
            simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hQ, Matrix.mul_one, Dz_mul_self]
    have hQ'det : Q'.det = 1 := by
      rw [hQ', Matrix.det_mul, hQdet, Dz_det]; norm_num
    have key := (so3_chiral_trace_cap Q' hQ'orth (orth_comm hQ'orth) hQ'det h12 h23 h30).2.2
    have e00 : Q' 0 0 = Q 0 0 := by simp [hQ', Dz, Matrix.mul_diagonal]
    have e11 : Q' 1 1 = Q 1 1 := by simp [hQ', Dz, Matrix.mul_diagonal]
    have e22 : Q' 2 2 = -Q 2 2 := by simp [hQ', Dz, Matrix.mul_diagonal]
    rw [e00, e11, e22] at key
    linarith
  · refine ⟨V * Dz * U.transpose, rfl, ?_, ?_, ?_⟩
    · simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Dz_transpose]
      calc U * (Dz * V.transpose) * (V * Dz * U.transpose)
          = U * (Dz * (V.transpose * V) * Dz) * U.transpose := by simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hV, Matrix.mul_one, Dz_mul_self, Matrix.mul_one, hUr]
    · rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, Dz_det]; linarith
    · rw [hA]
      have h1 : (V * Dz * U.transpose * (U * Sig σ₁ σ₂ σ₃ * V.transpose)).trace =
          (Dz * Sig σ₁ σ₂ σ₃).trace := by
        calc (V * Dz * U.transpose * (U * Sig σ₁ σ₂ σ₃ * V.transpose)).trace
            = (V * (Dz * ((U.transpose * U) * Sig σ₁ σ₂ σ₃)) * V.transpose).trace := by
              simp only [Matrix.mul_assoc]
          _ = (V.transpose * (V * (Dz * ((U.transpose * U) * Sig σ₁ σ₂ σ₃)))).trace := by
              rw [Matrix.trace_mul_comm (A := V * _)]
          _ = ((V.transpose * V) * (Dz * ((U.transpose * U) * Sig σ₁ σ₂ σ₃))).trace := by
              simp only [Matrix.mul_assoc]
          _ = (Dz * Sig σ₁ σ₂ σ₃).trace := by rw [hV, hU, Matrix.one_mul, Matrix.one_mul]
      rw [h1, trace_Dz_Sig]

/-- **Corollary (squared-error form: the `4 σ₃` gap).**  With `A = ∑ᵢ xᵢ yᵢᵀ` as in
`kabsch_so3_o3_trace_gap`, let `E R = ∑ᵢ ‖R xᵢ - yᵢ‖²` and `K = ∑ᵢ ‖xᵢ‖² + ∑ᵢ ‖yᵢ‖²`.
Then `R° = V Uᵀ` minimises `E` over `O(3)` with `E R° = K - 2 (σ₁+σ₂+σ₃)`; `R* = V diag(1,1,-1) Uᵀ`
minimises `E` over `SO(3)` with `E R* = K - 2 (σ₁+σ₂-σ₃)`; `E R* - E R° = 4 σ₃`. -/
theorem kabsch_so3_o3_sqerr_gap {N : ℕ} (x y : Fin N → (Fin 3 → ℝ))
    (U V : Matrix (Fin 3) (Fin 3) ℝ) {σ₁ σ₂ σ₃ : ℝ}
    (h12 : σ₂ ≤ σ₁) (h23 : σ₃ ≤ σ₂) (h30 : 0 ≤ σ₃)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hA : (∑ i : Fin N, Matrix.vecMulVec (x i) (y i)) = U * Sig σ₁ σ₂ σ₃ * V.transpose)
    (hdet : U.det * V.det = -1) :
    ∃ Ro Rs : Matrix (Fin 3) (Fin 3) ℝ, Ro = V * U.transpose ∧ Rs = V * Dz * U.transpose ∧
      Ro.transpose * Ro = 1 ∧ Ro.det = -1 ∧ Rs.transpose * Rs = 1 ∧ Rs.det = 1 ∧
      (∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 →
        ∑ i, sqNorm (Ro.mulVec (x i) - y i) ≤ ∑ i, sqNorm (R.mulVec (x i) - y i)) ∧
      (∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 → R.det = 1 →
        ∑ i, sqNorm (Rs.mulVec (x i) - y i) ≤ ∑ i, sqNorm (R.mulVec (x i) - y i)) ∧
      ∑ i, sqNorm (Rs.mulVec (x i) - y i) - ∑ i, sqNorm (Ro.mulVec (x i) - y i) = 4 * σ₃ := by
  obtain ⟨hO, ⟨Ro, hRoe, hRo, hRodet, hRotr⟩, hS, ⟨Rs, hRse, hRs, hRsdet, hRstr⟩⟩ :=
    kabsch_so3_o3_trace_gap _ U V h12 h23 h30 hU hV hA hdet
  have hE : ∀ R : Matrix (Fin 3) (Fin 3) ℝ, R.transpose * R = 1 →
      ∑ i, sqNorm (R.mulVec (x i) - y i) =
        ((∑ i, sqNorm (x i)) + ∑ i, sqNorm (y i)) -
          2 * (R * ∑ i : Fin N, Matrix.vecMulVec (x i) (y i)).trace := by
    intro R hR
    rw [kabsch_trace_equiv R hR x y, sum_dot_eq_trace]
  refine ⟨Ro, Rs, hRoe, hRse, hRo, hRodet, hRs, hRsdet, ?_, ?_, ?_⟩
  · intro R hR
    rw [hE Ro hRo, hE R hR]
    have := hO R hR
    linarith
  · intro R hR hRd
    rw [hE Rs hRs, hE R hR]
    have := hS R hR hRd
    linarith
  · rw [hE Ro hRo, hE Rs hRs]
    linarith

end Formal.Geometry.KabschRigid
