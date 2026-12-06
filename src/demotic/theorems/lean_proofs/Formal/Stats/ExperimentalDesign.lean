import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Topology.Instances.Matrix
import Mathlib.Topology.Order.Compact

/-!
# Optimal Experimental Design: Rank-one Updates, Kiefer–Wolfowitz Equivalence, Submodular Greedy Bound

Machine-checked Lean 4 / Mathlib formalization of optimal experimental design and Gaussian-process /
Bayesian linear active learning in `ℝ^d`:

1. `sherman_morrison_update`: exact Sherman–Morrison rank-1 covariance update
   `(A + v vᵀ)⁻¹ = A⁻¹ - (1 + vᵀ A⁻¹ v)⁻¹ (A⁻¹ v)(A⁻¹ v)ᵀ` and exact posterior predictive variance
   reduction `uᵀ A⁻¹ u - uᵀ (A + v vᵀ)⁻¹ u = (uᵀ A⁻¹ v)² / (1 + vᵀ A⁻¹ v) ≥ 0`.
2. `matrix_det_lemma`: exact rank-1 matrix determinant lemma `det(A + u vᵀ) = det(A)(1 + vᵀ A⁻¹ u)`
   and exact Gaussian mutual-information gain `ΔI(v | A) = (1/2) ln(1 + vᵀ A⁻¹ v)`.
3. `mi_monotone_submodular`: one-step comparison of the gains of `v` before/after adding `w` (Gaussian
   MI marginal gain is nonnegative and does not increase; equality iff `v ⊥_{A⁻¹} w`). The set-function
   statement is `gaussian_mi_set_function_monotone_submodular` (Part 6).
4. `two_candidate_corr_loss`: exact 2-candidate batch mutual-information formula
   `det(A + v₁ v₁ᵀ + v₂ v₂ᵀ) / det(A) = (1 + s₁)(1 + s₂) - ρ² s₁ s₂` and exact correlation loss.
5. `batch_mi_subadditive`: Hadamard / subadditivity batch information ceiling
   `(1/2) ln(det(A + ∑ v_i v_iᵀ) / det(A)) ≤ (1/2) ∑ ln(1 + v_iᵀ A⁻¹ v_i)` for any `k`-batch.
6. `equicorrelated_batch_mi`: exact closed-form determinant
   `det(I_k + K(s, ρ)) = (1 + (1 - ρ) s)^(k - 1) * (1 + (1 + (k - 1) ρ) s)` for an equicorrelated
   `k`-candidate batch and strict monotonicity showing lower correlation `ρ ∈ [0, 1]` strictly
   increases batch mutual information.
7. `kiefer_wolfowitz_equiv`: complete **Kiefer–Wolfowitz Equivalence Theorem** (1960) on finite
   design spaces: universal minimax variance lower bound `max_x φ(x)ᵀ M(w)⁻¹ φ(x) ≥ d`, exact
   directional derivative `(d/dt) ln det((1 - t) M + t φ(x) φ(x)ᵀ)|₀ = φ(x)ᵀ M⁻¹ φ(x) - d`, and
   equivalence **D-optimality ↔ G-optimality** (`max_x φ(x)ᵀ M(w*)⁻¹ φ(x) = d`); `exists_d_optimal_design`
   proves existence of a D-optimal design (compactness of the simplex) when some design has `M ≻ 0`.
8. `a_opt_d_opt_trace_chain`: the AM-GM-type A-opt / D-opt / trace chain
   `(1/d) tr(Λ⁻¹) ≥ (det Λ)^(-1/d) ≥ ((1/d) tr(Λ))⁻¹` for every `Λ ≻ 0` (no equality case stated).
9. `greedy_submodular_ratio` (Nemhauser–Wolsey–Fisher greedy bound for abstract monotone submodular
   `f`), `gaussian_mi_set_function_monotone_submodular` (`S ↦ ½ ln det(A + ∑_S v vᵀ)/det A` is
   normalized monotone submodular on finite sets) and `greedy_gaussian_mi_ratio` (their combination).
-/

open scoped BigOperators Matrix

namespace Solved.Stats.Design

open Matrix

/-! ### Core matrix helpers: rank-1 updates, symmetric square root, and log-det inequality -/

/-- Rank-1 symmetric outer product `v vᵀ`. -/
def rankOne {n : Type*} (v : n → ℝ) : Matrix n n ℝ :=
  Matrix.vecMulVec v v

/-- Quadratic form `uᵀ A v = dotProduct u (A *ᵥ v)`. -/
def quadForm {n : Type*} [Fintype n] (A : Matrix n n ℝ) (u v : n → ℝ) : ℝ :=
  dotProduct u (A *ᵥ v)

/-- Gaussian mutual information gain `(1/2) ln(det B / det A)` from precision `A` to `B`. -/
noncomputable def mutualInfoGain {n : Type*} [Fintype n] [DecidableEq n]
    (A B : Matrix n n ℝ) : ℝ :=
  (1 / 2 : ℝ) * Real.log (B.det / A.det)

/-- Design information matrix `M(w) = ∑ x, w(x) • (φ(x) φ(x)ᵀ)`. -/
def infoMatrix {α n : Type*} [Fintype α] (φ : α → n → ℝ) (w : α → ℝ) : Matrix n n ℝ :=
  ∑ x, w x • rankOne (φ x)

lemma rankOne_posSemidef {n : Type*} [Fintype n] (v : n → ℝ) : (rankOne v).PosSemidef := by
  let C : Matrix n Unit ℝ := Matrix.of fun i _ => v i
  have h : rankOne v = C * Cᴴ := by
    ext i j
    simp [C, rankOne, Matrix.vecMulVec_apply, Matrix.mul_apply]
  rw [h]
  exact Matrix.posSemidef_self_mul_conjTranspose C

lemma posDef_add_rankOne {n : Type*} [Fintype n] {A : Matrix n n ℝ}
    (hA : A.PosDef) (v : n → ℝ) : (A + rankOne v).PosDef :=
  hA.add_posSemidef (rankOne_posSemidef v)

lemma posDef_quadForm_nonneg {n : Type*} [Fintype n] {A : Matrix n n ℝ}
    (hA : A.PosDef) (v : n → ℝ) : 0 ≤ quadForm A v v := by
  simpa [quadForm] using hA.posSemidef.dotProduct_mulVec_nonneg v

lemma posDef_inv_symm {n : Type*} [Fintype n] [DecidableEq n] {A : Matrix n n ℝ}
    (hA : A.PosDef) : A⁻¹.IsHermitian :=
  (Matrix.posDef_inv_iff.mpr hA).isHermitian

lemma posDef_mul_inv {n : Type*} [Fintype n] [DecidableEq n] {A : Matrix n n ℝ}
    (hA : A.PosDef) : A * A⁻¹ = 1 :=
  Matrix.mul_nonsing_inv A (isUnit_iff_ne_zero.mpr (ne_of_gt hA.det_pos))

lemma posDef_inv_mul {n : Type*} [Fintype n] [DecidableEq n] {A : Matrix n n ℝ}
    (hA : A.PosDef) : A⁻¹ * A = 1 :=
  Matrix.nonsing_inv_mul A (isUnit_iff_ne_zero.mpr (ne_of_gt hA.det_pos))

lemma quadForm_symm {n : Type*} [Fintype n] {A : Matrix n n ℝ}
    (hA : A.IsHermitian) (u v : n → ℝ) :
    quadForm A u v = quadForm A v u := by
  unfold quadForm
  have hAt : Aᵀ = A := by simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hA.eq
  rw [dotProduct_comm, ← Matrix.vecMul_transpose, hAt, Matrix.dotProduct_mulVec]

lemma rankOne_mulVec {n : Type*} [Fintype n] (u v : n → ℝ) :
    rankOne u *ᵥ v = (dotProduct u v) • u := by
  ext i
  simp only [rankOne, Matrix.vecMulVec_apply, Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => by ring

lemma trace_mul_rankOne {n : Type*} [Fintype n] (A : Matrix n n ℝ) (v : n → ℝ) :
    (A * rankOne v).trace = quadForm A v v := by
  unfold Matrix.trace quadForm
  simp only [Matrix.diag_apply, Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply,
    Matrix.mulVec, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- Symmetric positive-definite inverse square root `A^{-1/2}` via Mathlib's spectral theorem. -/
noncomputable def posDefInvSqrt {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) : Matrix n n ℝ :=
  (hA.isHermitian.eigenvectorUnitary : Matrix n n ℝ)
    * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹)
    * (hA.isHermitian.eigenvectorUnitary : Matrix n n ℝ)ᴴ

lemma posDefInvSqrt_isHermitian {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) : (posDefInvSqrt hA).IsHermitian := by
  unfold posDefInvSqrt Matrix.IsHermitian
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    Matrix.diagonal_conjTranspose]
  simp only [star_trivial, Matrix.mul_assoc]

lemma posDefInvSqrt_sq {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) :
    posDefInvSqrt hA * posDefInvSqrt hA = A⁻¹ := by
  let U : Matrix n n ℝ := hA.isHermitian.eigenvectorUnitary.1
  have hU_mul : Uᴴ * U = 1 := by
    simpa [U, Matrix.star_eq_conjTranspose] using
      Unitary.coe_star_mul_self hA.isHermitian.eigenvectorUnitary
  have hU_mul' : U * Uᴴ = 1 := by
    simpa [U, Matrix.star_eq_conjTranspose] using
      Unitary.coe_mul_star_self hA.isHermitian.eigenvectorUnitary
  have hspec : A = U * Matrix.diagonal (hA.isHermitian.eigenvalues) * Uᴴ := by
    simpa [U, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose] using
      hA.isHermitian.spectral_theorem
  have hprod : posDefInvSqrt hA * posDefInvSqrt hA
      = U * Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹) * Uᴴ := by
    unfold posDefInvSqrt
    change U * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) * Uᴴ *
        (U * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) * Uᴴ) = _
    calc U * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) * Uᴴ *
          (U * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) * Uᴴ)
        = U * Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) *
            (Uᴴ * U) *
            Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) * Uᴴ := by
          simp [Matrix.mul_assoc]
      _ = U * (Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹) *
            Matrix.diagonal (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹)) * Uᴴ := by
          rw [hU_mul, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = U * Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹) * Uᴴ := by
          rw [Matrix.diagonal_mul_diagonal]
          have hdiag : (fun i => (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹ *
              (Real.sqrt (hA.isHermitian.eigenvalues i))⁻¹)
              = (fun i => (hA.isHermitian.eigenvalues i)⁻¹) := by
            ext i
            rw [← mul_inv, Real.mul_self_sqrt (le_of_lt (hA.eigenvalues_pos i))]
          rw [hdiag]
  have hmul_A : (posDefInvSqrt hA * posDefInvSqrt hA) * A = 1 := by
    calc (posDefInvSqrt hA * posDefInvSqrt hA) * A
        = (U * Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹) * Uᴴ) * A := by rw [hprod]
      _ = (U * Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹) * Uᴴ) *
            (U * Matrix.diagonal hA.isHermitian.eigenvalues * Uᴴ) := congrArg (_ * ·) hspec
      _ = U * (Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹) *
            (Uᴴ * U) * Matrix.diagonal hA.isHermitian.eigenvalues) * Uᴴ := by
          simp [Matrix.mul_assoc]
      _ = U * Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹ * hA.isHermitian.eigenvalues i) * Uᴴ := by
          rw [hU_mul, Matrix.mul_one, Matrix.diagonal_mul_diagonal]
      _ = U * 1 * Uᴴ := by
          have hd : Matrix.diagonal (fun i => (hA.isHermitian.eigenvalues i)⁻¹ * hA.isHermitian.eigenvalues i) = 1 := by
            ext i j
            by_cases hij : i = j
            · subst hij; simp [inv_mul_cancel₀ (ne_of_gt (hA.eigenvalues_pos i))]
            · simp [hij]
          rw [hd]
      _ = 1 := by rw [Matrix.mul_one, hU_mul']
  calc posDefInvSqrt hA * posDefInvSqrt hA
      = (posDefInvSqrt hA * posDefInvSqrt hA) * (A * A⁻¹) := by rw [posDef_mul_inv hA, Matrix.mul_one]
    _ = ((posDefInvSqrt hA * posDefInvSqrt hA) * A) * A⁻¹ := by simp only [Matrix.mul_assoc]
    _ = A⁻¹ := by rw [hmul_A, Matrix.one_mul]

/-- Fundamental log-det / trace inequality for positive definite matrices:
`ln(det B / det A) ≤ tr(A⁻¹ B) - d`. -/
lemma log_det_div_le_trace_sub {n : Type*} [Fintype n] [DecidableEq n]
    {A B : Matrix n n ℝ} (hA : A.PosDef) (hB : B.PosDef) :
    Real.log (B.det / A.det) ≤ (A⁻¹ * B).trace - (Fintype.card n : ℝ) := by
  let S := posDefInvSqrt hA
  have hS_herm : S.IsHermitian := posDefInvSqrt_isHermitian hA
  have hS_sq : S * S = A⁻¹ := posDefInvSqrt_sq hA
  have hS_inj : Function.Injective S.mulVec := by
    intro x y hxy
    have h1 := congrArg (fun z => (A * S) *ᵥ z) hxy
    simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc, hS_sq, posDef_mul_inv hA, Matrix.one_mulVec] at h1
    exact h1
  let C : Matrix n n ℝ := S * B * S
  have hC_posDef : C.PosDef := by
    have h1 : C = Sᴴ * B * S := by
      dsimp only [C]; rw [hS_herm.eq]
    rw [h1]
    exact hB.conjTranspose_mul_mul_same hS_inj
  have hC_det : C.det = B.det / A.det := by
    dsimp only [C]
    rw [Matrix.det_mul, Matrix.det_mul]
    have hS2 : S.det * S.det = (A.det)⁻¹ := by
      rw [← Matrix.det_mul, hS_sq, Matrix.det_nonsing_inv, Ring.inverse_eq_inv']
    calc S.det * B.det * S.det = B.det * (S.det * S.det) := by ring
      _ = B.det / A.det := by rw [hS2, div_eq_mul_inv]
  have hC_trace : C.trace = (A⁻¹ * B).trace := by
    dsimp only [C]
    rw [Matrix.trace_mul_cycle, hS_sq]
  rw [← hC_det, ← hC_trace, hC_posDef.isHermitian.det_eq_prod_eigenvalues,
    hC_posDef.isHermitian.trace_eq_sum_eigenvalues]
  simp only [RCLike.ofReal_real_eq_id, id_eq]
  rw [Real.log_prod (fun i _ => ne_of_gt (hC_posDef.eigenvalues_pos i))]
  calc ∑ i : n, Real.log (hC_posDef.isHermitian.eigenvalues i)
      ≤ ∑ i : n, (hC_posDef.isHermitian.eigenvalues i - 1) :=
        Finset.sum_le_sum fun i _ => Real.log_le_sub_one_of_pos (hC_posDef.eigenvalues_pos i)
    _ = (∑ i : n, hC_posDef.isHermitian.eigenvalues i) - (Fintype.card n : ℝ) := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]

/-! ### Part 1: Sherman–Morrison, Matrix Determinant Lemma, and MI Submodularity -/

/-- **Theorem 1 (Exact Sherman–Morrison rank-1 update & predictive variance drop)**:
For any positive definite `A ≻ 0` and vectors `v, u ∈ ℝ^n`:
1. `(A + v vᵀ)⁻¹ = A⁻¹ - (1 + vᵀ A⁻¹ v)⁻¹ • rankOne (A⁻¹ *ᵥ v)`,
2. Predictive variance at `u` drops by exactly `(uᵀ A⁻¹ v)² / (1 + vᵀ A⁻¹ v) ≥ 0`. -/
theorem sherman_morrison_update {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v u : n → ℝ) :
    let s := quadForm A⁻¹ v v
    let B := A + rankOne v
    B⁻¹ = A⁻¹ - (1 / (1 + s)) • rankOne (A⁻¹ *ᵥ v)
      ∧ quadForm A⁻¹ u u - quadForm B⁻¹ u u = quadForm A⁻¹ u v ^ 2 / (1 + s)
      ∧ 0 ≤ quadForm A⁻¹ u u - quadForm B⁻¹ u u := by
  intro s B
  have hAinv : A⁻¹.PosDef := Matrix.posDef_inv_iff.mpr hA
  have hs_nn : 0 ≤ s := posDef_quadForm_nonneg hAinv v
  have h1s_pos : 0 < 1 + s := by linarith
  have hB_pd : B.PosDef := posDef_add_rankOne hA v
  let R : Matrix n n ℝ := A⁻¹ - (1 / (1 + s)) • rankOne (A⁻¹ *ᵥ v)
  -- Verify B * R = 1 directly!
  have hBR : B * R = 1 := by
    dsimp only [B, R]
    have h1 : A * rankOne (A⁻¹ *ᵥ v) = Matrix.vecMulVec v (A⁻¹ *ᵥ v) := by
      ext i j
      simp only [Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply]
      have hsum : ∑ k, A i k * ((A⁻¹ *ᵥ v) k * (A⁻¹ *ᵥ v) j)
          = (∑ k, A i k * (A⁻¹ *ᵥ v) k) * (A⁻¹ *ᵥ v) j := by
        rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun k _ => by ring
      rw [hsum]
      have hmul : (A *ᵥ (A⁻¹ *ᵥ v)) i = v i := by
        rw [Matrix.mulVec_mulVec, posDef_mul_inv hA, Matrix.one_mulVec]
      simpa [Matrix.mulVec, dotProduct] using congrArg (· * (A⁻¹ *ᵥ v) j) hmul
    have h2 : rankOne v * A⁻¹ = Matrix.vecMulVec v (A⁻¹ *ᵥ v) := by
      ext i j
      simp only [Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply]
      have hsym : ∀ k, A⁻¹ k j = A⁻¹ j k := fun k => by
        have h := congrFun (congrFun hAinv.isHermitian.eq j) k
        simpa [Matrix.conjTranspose_apply] using h
      simp_rw [hsym]
      simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => by ring
    have h3 : rankOne v * rankOne (A⁻¹ *ᵥ v) = s • Matrix.vecMulVec v (A⁻¹ *ᵥ v) := by
      ext i j
      simp only [Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply, Matrix.smul_apply, smul_eq_mul]
      have hrew : ∑ k, v i * v k * ((A⁻¹ *ᵥ v) k * (A⁻¹ *ᵥ v) j)
          = (∑ k, v k * (A⁻¹ *ᵥ v) k) * (v i * (A⁻¹ *ᵥ v) j) := by
        rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun k _ => by ring
      rw [hrew]; rfl
    rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_smul,
      posDef_mul_inv hA, h1, h2, h3, smul_smul]
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    field_simp [ne_of_gt h1s_pos]
    ring
  have hBinv_eq : B⁻¹ = R := by
    calc B⁻¹ = B⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = B⁻¹ * (B * R) := by rw [hBR]
      _ = (B⁻¹ * B) * R := by rw [Matrix.mul_assoc]
      _ = R := by rw [posDef_inv_mul hB_pd, Matrix.one_mul]
  have hdrop : quadForm A⁻¹ u u - quadForm B⁻¹ u u = quadForm A⁻¹ u v ^ 2 / (1 + s) := by
    rw [hBinv_eq]
    dsimp only [R]; unfold quadForm
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul,
      rankOne_mulVec, dotProduct_smul, smul_eq_mul]
    have hsym : dotProduct (A⁻¹ *ᵥ v) u = quadForm A⁻¹ u v := by
      rw [dotProduct_comm]; rfl
    have hsym2 : dotProduct u (A⁻¹ *ᵥ v) = quadForm A⁻¹ u v := rfl
    rw [hsym, hsym2]; ring
  exact ⟨hBinv_eq, hdrop, by rw [hdrop]; positivity⟩

/-- **Theorem 2 (Exact Matrix Determinant Lemma & Rank-1 Mutual Information Gain)**:
1. For ANY vectors `u, v ∈ ℝ^n`: `det(1 + vecMulVec u v) = 1 + dotProduct v u`,
2. For ANY positive definite `A ≻ 0` and `v ∈ ℝ^n`:
   `det(A + v vᵀ) = det(A) * (1 + vᵀ A⁻¹ v)` and
   `mutualInfoGain A (A + v vᵀ) = (1/2) * ln(1 + vᵀ A⁻¹ v)`. -/
theorem matrix_det_lemma {n : Type*} [Fintype n] [DecidableEq n] :
    (∀ u v : n → ℝ, (1 + Matrix.vecMulVec u v).det = 1 + dotProduct v u)
      ∧ ∀ {A : Matrix n n ℝ}, A.PosDef → ∀ v : n → ℝ,
          (A + rankOne v).det = A.det * (1 + quadForm A⁻¹ v v)
            ∧ mutualInfoGain A (A + rankOne v) = (1 / 2 : ℝ) * Real.log (1 + quadForm A⁻¹ v v) := by
  have hunit : ∀ u v : n → ℝ, (1 + Matrix.vecMulVec u v).det = 1 + dotProduct v u := by
    intro u v
    -- Apply Schur complement in both directions to M = fromBlocks 1 (-vᵀ) u 1 on Unit ⊕ n!
    let B : Matrix Unit n ℝ := Matrix.of fun _ j => -v j
    let C : Matrix n Unit ℝ := Matrix.of fun i _ => u i
    let _ : Invertible (1 : Matrix Unit Unit ℝ) := invertibleOne
    let _ : Invertible (1 : Matrix n n ℝ) := invertibleOne
    have h1 := Matrix.det_fromBlocks₁₁ (1 : Matrix Unit Unit ℝ) B C (1 : Matrix n n ℝ)
    have h2 := Matrix.det_fromBlocks₂₂ (1 : Matrix Unit Unit ℝ) B C (1 : Matrix n n ℝ)
    have hschur1 : (1 : Matrix n n ℝ) - C * ⅟(1 : Matrix Unit Unit ℝ) * B
        = 1 + Matrix.vecMulVec u v := by
      ext i j
      simp [B, C, Matrix.mul_apply, Matrix.vecMulVec_apply]
    have hschur2 : (1 : Matrix Unit Unit ℝ) - B * ⅟(1 : Matrix n n ℝ) * C
        = Matrix.of (fun _ _ : Unit => 1 + dotProduct v u) := by
      ext ⟨⟩ ⟨⟩
      simp [B, C, Matrix.mul_apply, dotProduct]
    rw [Matrix.det_one, one_mul, hschur1] at h1
    rw [Matrix.det_one, one_mul, hschur2,
      Matrix.det_unique (Matrix.of (fun _ _ : Unit => 1 + dotProduct v u))] at h2
    simpa using h1.symm.trans h2
  refine ⟨hunit, fun {A} hA v => ?_⟩
  have hfact : A + rankOne v = A * (1 + Matrix.vecMulVec (A⁻¹ *ᵥ v) v) := by
    rw [Matrix.mul_add, Matrix.mul_one]
    congr 1
    ext i j
    simp only [Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply]
    have hsum : ∑ k, A i k * ((A⁻¹ *ᵥ v) k * v j) = (∑ k, A i k * (A⁻¹ *ᵥ v) k) * v j := by
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun k _ => by ring
    rw [hsum]
    have hmul : (A *ᵥ (A⁻¹ *ᵥ v)) i = v i := by
      rw [Matrix.mulVec_mulVec, posDef_mul_inv hA, Matrix.one_mulVec]
    simpa [Matrix.mulVec, dotProduct] using (congrArg (· * v j) hmul).symm
  have hdet : (A + rankOne v).det = A.det * (1 + quadForm A⁻¹ v v) := by
    rw [hfact, Matrix.det_mul, hunit]; rfl
  have hmi : mutualInfoGain A (A + rankOne v) = (1 / 2 : ℝ) * Real.log (1 + quadForm A⁻¹ v v) := by
    unfold mutualInfoGain
    rw [hdet, mul_div_cancel_left₀ _ (ne_of_gt hA.det_pos)]
  exact ⟨hdet, hmi⟩

/-- **Theorem 3 (One-step monotonicity & diminishing returns of Gaussian MI under rank-1 updates)**:
For any positive definite `A ≻ 0` and any two designs `v, w ∈ ℝ^n`:
1. `0 ≤ mutualInfoGain A (A + v vᵀ)` (monotonicity),
2. `mutualInfoGain (A + w wᵀ) (A + w wᵀ + v vᵀ) ≤ mutualInfoGain A (A + v vᵀ)` (submodularity),
3. Equality in (2) holds **if and only if** `v` and `w` are `A⁻¹`-orthogonal (`vᵀ A⁻¹ w = 0`). -/
theorem mi_monotone_submodular {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v w : n → ℝ) :
    0 ≤ mutualInfoGain A (A + rankOne v)
      ∧ mutualInfoGain (A + rankOne w) (A + rankOne w + rankOne v) ≤ mutualInfoGain A (A + rankOne v)
      ∧ (mutualInfoGain (A + rankOne w) (A + rankOne w + rankOne v) = mutualInfoGain A (A + rankOne v)
          ↔ quadForm A⁻¹ v w = 0) := by
  have hAinv : A⁻¹.PosDef := Matrix.posDef_inv_iff.mpr hA
  have hAw : (A + rankOne w).PosDef := posDef_add_rankOne hA w
  have hsv : 0 ≤ quadForm A⁻¹ v v := posDef_quadForm_nonneg hAinv v
  have hsw : 0 ≤ quadForm A⁻¹ w w := posDef_quadForm_nonneg hAinv w
  have hsv' : 0 ≤ quadForm (A + rankOne w)⁻¹ v v :=
    posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr hAw) v
  have hmi1 := (matrix_det_lemma.2 hA v).2
  have hmi2 := (matrix_det_lemma.2 hAw v).2
  have hsm := (sherman_morrison_update hA w v).2.1
  have hmon : 0 ≤ mutualInfoGain A (A + rankOne v) := by
    rw [hmi1]
    exact mul_nonneg (by norm_num) (Real.log_nonneg (by linarith))
  have hq_le : quadForm (A + rankOne w)⁻¹ v v ≤ quadForm A⁻¹ v v := by
    have hnn : 0 ≤ quadForm A⁻¹ v w ^ 2 / (1 + quadForm A⁻¹ w w) := by positivity
    linarith
  have hsubmod : mutualInfoGain (A + rankOne w) (A + rankOne w + rankOne v)
      ≤ mutualInfoGain A (A + rankOne v) := by
    rw [hmi1, hmi2]
    exact mul_le_mul_of_nonneg_left
      (Real.log_le_log (by linarith) (by linarith)) (by norm_num)
  have heq_iff :
      mutualInfoGain (A + rankOne w) (A + rankOne w + rankOne v) = mutualInfoGain A (A + rankOne v)
        ↔ quadForm A⁻¹ v w = 0 := by
    rw [hmi1, hmi2]
    constructor
    · intro heq
      have hlog : Real.log (1 + quadForm (A + rankOne w)⁻¹ v v) = Real.log (1 + quadForm A⁻¹ v v) := by
        linarith
      have harg : 1 + quadForm (A + rankOne w)⁻¹ v v = 1 + quadForm A⁻¹ v v :=
        Real.log_injOn_pos (Set.mem_Ioi.mpr (by linarith)) (Set.mem_Ioi.mpr (by linarith)) hlog
      have hdiv0 : quadForm A⁻¹ v w ^ 2 / (1 + quadForm A⁻¹ w w) = 0 := by linarith
      have hsq0 : quadForm A⁻¹ v w ^ 2 = 0 :=
        (div_eq_zero_iff.mp hdiv0).resolve_right (ne_of_gt (by linarith))
      exact sq_eq_zero_iff.mp hsq0
    · intro h0
      have hqeq : quadForm (A + rankOne w)⁻¹ v v = quadForm A⁻¹ v v := by
        rw [h0, zero_pow two_ne_zero, zero_div] at hsm; linarith
      rw [hqeq]
  exact ⟨hmon, hsubmod, heq_iff⟩

/-! ### Part 2: Batch Correlation Loss, Subadditivity, and Equicorrelated Batch MI -/

/-- **Theorem 4 (Exact 2-candidate batch determinant & correlation information loss)**:
For any positive definite `A ≻ 0` and two candidates `v₁, v₂ ∈ ℝ^n` with `s₁ = v₁ᵀ A⁻¹ v₁`,
`s₂ = v₂ᵀ A⁻¹ v₂`, and `c = v₁ᵀ A⁻¹ v₂`:
`(A + v₁ v₁ᵀ + v₂ v₂ᵀ).det / A.det = (1 + s₁)(1 + s₂) - c²`. -/
theorem two_candidate_corr_loss {n : Type*} [Fintype n] [DecidableEq n]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v₁ v₂ : n → ℝ) :
    let s₁ := quadForm A⁻¹ v₁ v₁
    let s₂ := quadForm A⁻¹ v₂ v₂
    let c := quadForm A⁻¹ v₁ v₂
    (A + rankOne v₁ + rankOne v₂).det / A.det = (1 + s₁) * (1 + s₂) - c ^ 2
      ∧ mutualInfoGain A (A + rankOne v₁ + rankOne v₂)
          ≤ (1 / 2 : ℝ) * Real.log (1 + s₁) + (1 / 2 : ℝ) * Real.log (1 + s₂) := by
  intro s₁ s₂ c
  have hAinv : A⁻¹.PosDef := Matrix.posDef_inv_iff.mpr hA
  have hA1 : (A + rankOne v₁).PosDef := posDef_add_rankOne hA v₁
  have hs₁ : 0 ≤ s₁ := posDef_quadForm_nonneg hAinv v₁
  have hs₂ : 0 ≤ s₂ := posDef_quadForm_nonneg hAinv v₂
  have hd1 := (matrix_det_lemma.2 hA v₁).1
  have hd2 := (matrix_det_lemma.2 hA1 v₂).1
  have hsm := (sherman_morrison_update hA v₁ v₂).2.1
  have hsym : quadForm A⁻¹ v₂ v₁ = c := quadForm_symm hAinv.isHermitian v₂ v₁
  have hq2 : quadForm (A + rankOne v₁)⁻¹ v₂ v₂ = s₂ - c ^ 2 / (1 + s₁) := by
    rw [hsym] at hsm; linarith
  have hdet_ratio : (A + rankOne v₁ + rankOne v₂).det / A.det = (1 + s₁) * (1 + s₂) - c ^ 2 := by
    rw [hd2, hd1, hq2]
    field_simp [ne_of_gt hA.det_pos, ne_of_gt (show 0 < 1 + s₁ by linarith)]
    ring
  have hle : mutualInfoGain A (A + rankOne v₁ + rankOne v₂)
      ≤ (1 / 2 : ℝ) * Real.log (1 + s₁) + (1 / 2 : ℝ) * Real.log (1 + s₂) := by
    unfold mutualInfoGain
    rw [hdet_ratio, ← mul_add, ← Real.log_mul (ne_of_gt (by linarith)) (ne_of_gt (by linarith))]
    have hpos : 0 < (1 + s₁) * (1 + s₂) - c ^ 2 := by
      rw [← hdet_ratio]; exact div_pos (posDef_add_rankOne hA1 v₂).det_pos hA.det_pos
    exact mul_le_mul_of_nonneg_left (Real.log_le_log hpos (by nlinarith [sq_nonneg c])) (by norm_num)
  exact ⟨hdet_ratio, hle⟩

/-- **Theorem 5 (Batch mutual-information subadditivity / independence ceiling)**:
For any positive definite `A ≻ 0` and any `k` candidate designs `v : Fin k → n → ℝ`:
`mutualInfoGain A (A + ∑ i, v_i v_iᵀ) ≤ ∑ i, (1/2) * ln(1 + v_iᵀ A⁻¹ v_i)`. -/
theorem batch_mi_subadditive {n : Type*} [Fintype n] [DecidableEq n] :
    ∀ (k : ℕ) {A : Matrix n n ℝ} (_hA : A.PosDef) (v : Fin k → n → ℝ),
      mutualInfoGain A (A + ∑ i : Fin k, rankOne (v i))
        ≤ ∑ i : Fin k, (1 / 2 : ℝ) * Real.log (1 + quadForm A⁻¹ (v i) (v i))
  | 0, A, hA, _ => by
    unfold mutualInfoGain
    simp [div_self (ne_of_gt hA.det_pos)]
  | k + 1, A, hA, v => by
    let B : Matrix n n ℝ := A + ∑ i : Fin k, rankOne (v i.castSucc)
    have hsum_psd : (∑ i : Fin k, rankOne (v i.castSucc)).PosSemidef := by
      induction k with
      | zero => simp [Matrix.PosSemidef.zero]
      | succ m ih =>
        rw [Fin.sum_univ_castSucc]
        exact (ih (fun j => v j.castSucc)).add (rankOne_posSemidef _)
    have hB : B.PosDef := hA.add_posSemidef hsum_psd
    have hsplit : A + ∑ i : Fin (k + 1), rankOne (v i) = B + rankOne (v (Fin.last k)) := by
      rw [Fin.sum_univ_castSucc, ← add_assoc]
    have htel : mutualInfoGain A (B + rankOne (v (Fin.last k)))
        = mutualInfoGain A B + mutualInfoGain B (B + rankOne (v (Fin.last k))) := by
      unfold mutualInfoGain
      have hrat : (B + rankOne (v (Fin.last k))).det / A.det
          = (B.det / A.det) * ((B + rankOne (v (Fin.last k))).det / B.det) := by
        field_simp [ne_of_gt hA.det_pos, ne_of_gt hB.det_pos]
      rw [hrat, Real.log_mul (ne_of_gt (div_pos hB.det_pos hA.det_pos))
        (ne_of_gt (div_pos (posDef_add_rankOne hB _).det_pos hB.det_pos))]
      ring
    -- Show quadForm B⁻¹ u u ≤ quadForm A⁻¹ u u by induction on k using Sherman–Morrison!
    have hprec_drop : ∀ (m : ℕ) {M : Matrix n n ℝ} (hM : M.PosDef) (w : Fin m → n → ℝ) (u : n → ℝ),
        quadForm (M + ∑ i : Fin m, rankOne (w i))⁻¹ u u ≤ quadForm M⁻¹ u u := by
      intro m
      induction m with
      | zero => intro M _ _ u; simp
      | succ j ih =>
        intro M hM w u
        have hM1 : (M + rankOne (w 0)).PosDef := posDef_add_rankOne hM (w 0)
        have hrew : M + ∑ i : Fin (j + 1), rankOne (w i)
            = (M + rankOne (w 0)) + ∑ i : Fin j, rankOne (w i.succ) := by
          rw [Fin.sum_univ_succ, add_assoc]
        rw [hrew]
        exact le_trans (ih hM1 (fun i => w i.succ) u)
          (by linarith [(sherman_morrison_update hM (w 0) u).2.2])
    have hlast_le : mutualInfoGain B (B + rankOne (v (Fin.last k)))
        ≤ (1 / 2 : ℝ) * Real.log (1 + quadForm A⁻¹ (v (Fin.last k)) (v (Fin.last k))) := by
      rw [(matrix_det_lemma.2 hB (v (Fin.last k))).2]
      have hq_nn : 0 ≤ quadForm B⁻¹ (v (Fin.last k)) (v (Fin.last k)) :=
        posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr hB) _
      have hq_le := hprec_drop k hA (fun i => v i.castSucc) (v (Fin.last k))
      exact mul_le_mul_of_nonneg_left (Real.log_le_log (by linarith) (by linarith)) (by norm_num)
    have hih := batch_mi_subadditive k hA (fun i => v i.castSucc)
    rw [hsplit, htel, Fin.sum_univ_castSucc]
    linarith

/-- Equicorrelated `k × k` GP Gram matrix `K_{ij} = s` (`i = j`), `ρ s` (`i ≠ j`). -/
def equicorrGram (k : ℕ) (s ρ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  ((1 - ρ) * s) • (1 : Matrix (Fin k) (Fin k) ℝ) + (ρ * s) • rankOne (fun _ : Fin k => (1 : ℝ))

/-- **Theorem 6 (Exact closed-form MI of an equicorrelated `k`-candidate batch & correlation monotonicity)**:
For `k ≥ 1`, `s > 0`, and `ρ ≤ 1` with `1 + (1 - ρ) s > 0`:
1. `det(I_k + K(s, ρ)) = (1 + (1 - ρ) s)^(k - 1) * (1 + (1 + (k - 1) ρ) s)`,
2. For `k ≥ 2` and `0 ≤ ρ₁ < ρ₂ ≤ 1`, strictly higher pairwise correlation strictly REDUCES
   batch information gain: `det(I_k + K(s, ρ₂)) < det(I_k + K(s, ρ₁))`. -/
theorem equicorrelated_batch_mi {k : ℕ} (hk : 0 < k) {s : ℝ} (hs : 0 < s) :
    (∀ ρ : ℝ, 0 < 1 + (1 - ρ) * s →
        ((1 : Matrix (Fin k) (Fin k) ℝ) + equicorrGram k s ρ).det
          = (1 + (1 - ρ) * s) ^ (k - 1) * (1 + (1 + ((k : ℝ) - 1) * ρ) * s))
      ∧ (2 ≤ k → ∀ ρ₁ ρ₂ : ℝ, 0 ≤ ρ₁ → ρ₁ < ρ₂ → ρ₂ ≤ 1 →
          ((1 : Matrix (Fin k) (Fin k) ℝ) + equicorrGram k s ρ₂).det
            < ((1 : Matrix (Fin k) (Fin k) ℝ) + equicorrGram k s ρ₁).det) := by
  have hdet_eq : ∀ ρ : ℝ, 0 < 1 + (1 - ρ) * s →
      ((1 : Matrix (Fin k) (Fin k) ℝ) + equicorrGram k s ρ).det
        = (1 + (1 - ρ) * s) ^ (k - 1) * (1 + (1 + ((k : ℝ) - 1) * ρ) * s) := by
    intro ρ hα
    set α : ℝ := 1 + (1 - ρ) * s
    have hα_ne : α ≠ 0 := ne_of_gt hα
    have hmat : (1 : Matrix (Fin k) (Fin k) ℝ) + equicorrGram k s ρ
        = α • ((1 : Matrix (Fin k) (Fin k) ℝ)
            + Matrix.vecMulVec (fun _ : Fin k => ρ * s / α) (fun _ : Fin k => (1 : ℝ))) := by
      ext i j
      unfold equicorrGram rankOne
      simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, Matrix.vecMulVec_apply,
        smul_eq_mul]
      by_cases hij : i = j
      · subst hij; simp only [↓reduceIte, mul_one]; field_simp [hα_ne]; dsimp only [α]; ring
      · simp only [hij, ↓reduceIte, mul_zero, zero_add, mul_one]; field_simp [hα_ne]
    rw [hmat, Matrix.det_smul, Fintype.card_fin, matrix_det_lemma.1]
    have hdot : dotProduct (fun _ : Fin k => (1 : ℝ)) (fun _ : Fin k => ρ * s / α) = (k : ℝ) * (ρ * s / α) := by
      simp [dotProduct, Finset.sum_const, nsmul_eq_mul]
    rw [hdot]
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hk)
    simp only [Nat.succ_sub_one, pow_succ]
    field_simp [hα_ne]
    dsimp only [α]
    push_cast
    ring
  refine ⟨hdet_eq, fun hk2 ρ₁ ρ₂ hρ₁ hlt hρ₂ => ?_⟩
  have hα₁ : 0 < 1 + (1 - ρ₁) * s := by nlinarith
  have hα₂ : 0 < 1 + (1 - ρ₂) * s := by nlinarith
  rw [hdet_eq ρ₁ hα₁, hdet_eq ρ₂ hα₂]
  -- Show f(ρ) = (1 + (1 - ρ) s)^(k - 1) * (1 + (1 + (k - 1) ρ) s) is strictly decreasing on [0, 1]!
  let f : ℝ → ℝ := fun ρ => (1 + (1 - ρ) * s) ^ (k - 1) * (1 + (1 + ((k : ℝ) - 1) * ρ) * s)
  have hf_deriv : ∀ ρ : ℝ, HasDerivAt f
      (-(k - 1 : ℝ) * (k : ℝ) * s ^ 2 * ρ * (1 + (1 - ρ) * s) ^ (k - 2)) ρ := by
    intro ρ
    have h1 : HasDerivAt (fun t : ℝ => 1 + (1 - t) * s) (-s) ρ := by
      have ha : HasDerivAt (fun t : ℝ => 1 - t) (-1) ρ := by simpa using (hasDerivAt_id' ρ).const_sub 1
      simpa using (ha.mul_const s).const_add 1
    have h1p : HasDerivAt (fun t : ℝ => (1 + (1 - t) * s) ^ (k - 1))
        (((k - 1 : ℕ) : ℝ) * (1 + (1 - ρ) * s) ^ (k - 1 - 1) * (-s)) ρ :=
      h1.pow (k - 1)
    have h2 : HasDerivAt (fun t : ℝ => 1 + (1 + ((k : ℝ) - 1) * t) * s) (((k : ℝ) - 1) * s) ρ := by
      have ha : HasDerivAt (fun t : ℝ => 1 + ((k : ℝ) - 1) * t) ((k : ℝ) - 1) ρ := by
        simpa using ((hasDerivAt_id' ρ).const_mul ((k : ℝ) - 1)).const_add 1
      simpa using (ha.mul_const s).const_add 1
    convert h1p.mul h2 using 1
    have hk_sub1 : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega : 1 ≤ k), Nat.cast_one]
    have hk_pow : (1 + (1 - ρ) * s) ^ (k - 1) = (1 + (1 - ρ) * s) ^ (k - 2) * (1 + (1 - ρ) * s) := by
      have heq : k - 1 = (k - 2) + 1 := by omega
      rw [heq, pow_succ]
    have hk_sub2 : k - 1 - 1 = k - 2 := by omega
    rw [hk_sub1, hk_sub2, hk_pow]
    ring
  have hcont : ContinuousOn f (Set.Icc ρ₁ ρ₂) := fun ρ _ => (hf_deriv ρ).continuousAt.continuousWithinAt
  have hdiff : DifferentiableOn ℝ f (Set.Ioo ρ₁ ρ₂) := fun ρ _ => (hf_deriv ρ).differentiableAt.differentiableWithinAt
  obtain ⟨c, hc_mem, hc_eq⟩ := exists_deriv_eq_slope f hlt hcont hdiff
  have hdc : deriv f c = -((k : ℝ) - 1) * (k : ℝ) * s ^ 2 * c * (1 + (1 - c) * s) ^ (k - 2) :=
    (hf_deriv c).deriv
  have hc_pos : 0 < c := lt_of_le_of_lt hρ₁ hc_mem.1
  have hc_le1 : c ≤ 1 := le_trans (le_of_lt hc_mem.2) hρ₂
  have hkm1 : 0 < (k : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk2
    linarith
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hbase_pos : 0 < 1 + (1 - c) * s := by nlinarith
  have hdc_neg : deriv f c < 0 := by
    rw [hdc]
    have hpos : 0 < ((k : ℝ) - 1) * (k : ℝ) * s ^ 2 * c * (1 + (1 - c) * s) ^ (k - 2) := by positivity
    linarith
  have hslope_neg : (f ρ₂ - f ρ₁) / (ρ₂ - ρ₁) < 0 := by linarith
  have hsub_neg := (div_neg_iff.mp hslope_neg).resolve_left (fun h => by linarith)
  linarith [hsub_neg.1]

/-! ### Part 3: Kiefer–Wolfowitz Equivalence Theorem (D-Optimality ↔ G-Optimality) -/

/-- **Theorem 7 (Kiefer–Wolfowitz Equivalence Theorem on finite design spaces; Kiefer–Wolfowitz 1960)**:
For any finite design space `α`, feature map `φ : α → n → ℝ`, and design weighting `w : α → ℝ`
(`w x ≥ 0`, `∑ w x = 1`) with positive definite information matrix `M = infoMatrix φ w ≻ 0`:
1. **(Universal trace identity & G-optimality floor):**
   `∑ x, w x * φ(x)ᵀ M⁻¹ φ(x) = d`, hence `∃ x, d ≤ φ(x)ᵀ M⁻¹ φ(x)`,
2. **(Exact directional derivative of `ln det M`):** For every `x ∈ α`,
   `HasDerivAt (fun t => ln det((1 - t) M + t φ(x) φ(x)ᵀ)) (φ(x)ᵀ M⁻¹ φ(x) - d) 0`,
3. **(D-optimality ↔ G-optimality):**
   - If `w` is D-optimal (`det(infoMatrix φ w') ≤ det(infoMatrix φ w)` for every simplex `w'`),
     then `∀ x, φ(x)ᵀ M⁻¹ φ(x) ≤ d` (and max equals `d`);
   - Conversely, if `∀ x, φ(x)ᵀ M⁻¹ φ(x) ≤ d` (G-optimal), then `w` is globally D-optimal
     (`det(infoMatrix φ w') ≤ det(infoMatrix φ w)` for every simplex `w'` with `infoMatrix φ w' ≻ 0`). -/
theorem kiefer_wolfowitz_equiv {α n : Type*} [Fintype α] [Nonempty α] [Fintype n] [DecidableEq n]
    (φ : α → n → ℝ) {w : α → ℝ} (hw0 : ∀ x, 0 ≤ w x) (hw1 : ∑ x, w x = 1)
    (hM : (infoMatrix φ w).PosDef) :
    let M := infoMatrix φ w
    let d : ℝ := (Fintype.card n : ℝ)
    (∑ x, w x * quadForm M⁻¹ (φ x) (φ x) = d)
      ∧ (∃ x : α, d ≤ quadForm M⁻¹ (φ x) (φ x))
      ∧ (∀ x : α, HasDerivAt
            (fun t : ℝ => Real.log ((1 - t) • M + t • rankOne (φ x)).det)
            (quadForm M⁻¹ (φ x) (φ x) - d) 0)
      ∧ ((∀ w' : α → ℝ, (∀ y, 0 ≤ w' y) → ∑ y, w' y = 1 → (infoMatrix φ w').PosDef →
            (infoMatrix φ w').det ≤ M.det)
          ↔ (∀ x : α, quadForm M⁻¹ (φ x) (φ x) ≤ d)) := by
  intro M d
  -- 1. Universal trace identity ∑ w x * φ(x)ᵀ M⁻¹ φ(x) = tr(M⁻¹ M) = d
  have htrace_id : ∑ x, w x * quadForm M⁻¹ (φ x) (φ x) = d := by
    have hmul_sum : M⁻¹ * M = ∑ x, w x • (M⁻¹ * rankOne (φ x)) := by
      dsimp only [M]; unfold infoMatrix
      rw [Matrix.mul_sum]
      refine Finset.sum_congr rfl fun x _ => Matrix.mul_smul _ _ _
    have htr : (M⁻¹ * M).trace = ∑ x, w x * quadForm M⁻¹ (φ x) (φ x) := by
      rw [hmul_sum, Matrix.trace_sum]
      refine Finset.sum_congr rfl fun x _ => by rw [Matrix.trace_smul, smul_eq_mul, trace_mul_rankOne]
    rw [← htr, posDef_inv_mul hM, Matrix.trace_one]
  have hexists_ge : ∃ x : α, d ≤ quadForm M⁻¹ (φ x) (φ x) := by
    by_contra hall
    push Not at hall
    have hne : ∃ x₀ : α, 0 < w x₀ := by
      by_contra h0; push Not at h0
      have hz : ∀ x, w x = 0 := fun x => le_antisymm (h0 x) (hw0 x)
      linarith [Finset.sum_eq_zero (s := Finset.univ) fun x _ => hz x]
    obtain ⟨x₀, hx₀⟩ := hne
    have hlt : ∑ x, w x * quadForm M⁻¹ (φ x) (φ x) < ∑ x, w x * d :=
      Finset.sum_lt_sum (fun x _ => mul_le_mul_of_nonneg_left (le_of_lt (hall x)) (hw0 x))
        ⟨x₀, Finset.mem_univ x₀, mul_lt_mul_of_pos_left (hall x₀) hx₀⟩
    rw [← Finset.sum_mul, hw1, one_mul] at hlt
    linarith
  -- 2. Exact directional derivative via Matrix Determinant Lemma!
  have hderiv : ∀ x : α, HasDerivAt
      (fun t : ℝ => Real.log ((1 - t) • M + t • rankOne (φ x)).det)
      (quadForm M⁻¹ (φ x) (φ x) - d) 0 := by
    intro x
    set qx := quadForm M⁻¹ (φ x) (φ x)
    have hqx_nn : 0 ≤ qx := posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr hM) (φ x)
    -- On t ∈ (-1/2, 1/2), (1 - t) • M + t • rankOne (φ x) = (1 - t) • (M + (t/(1-t)) • rankOne (φ x))
    let g : ℝ → ℝ := fun t => Real.log M.det + d * Real.log (1 - t) + Real.log (1 + t / (1 - t) * qx)
    have hge_ev : (fun t : ℝ => Real.log ((1 - t) • M + t • rankOne (φ x)).det)
        =ᶠ[nhds 0] g := by
      let δ : ℝ := min (1 / 2 : ℝ) (1 / (2 * (qx + 1)))
      have hδ : 0 < δ := lt_min (by norm_num) (by positivity)
      refine Filter.eventually_of_mem (Ioo_mem_nhds (neg_lt_zero.mpr hδ) hδ) fun t ht => ?_
      have ht_lt1 : t < 1 := lt_trans ht.2 (lt_of_le_of_lt (min_le_left _ _) (by norm_num))
      have h1mt : 0 < 1 - t := by linarith
      have h1mt_ge : 1 / 2 < 1 - t := by
        have : t < 1 / 2 := lt_of_lt_of_le ht.2 (min_le_left _ _)
        linarith
      have harg_pos : 0 < 1 + t / (1 - t) * qx := by
        have hlo : -(1 / (2 * (qx + 1))) < t := lt_of_le_of_lt (neg_le_neg (min_le_right _ _)) ht.1
        have hdiv : -(1 / (qx + 1)) < t / (1 - t) := by
          rw [lt_div_iff₀ h1mt]
          have h1 : -(1 / (qx + 1)) * (1 - t) ≤ -(1 / (qx + 1)) * (1 / 2) := by
            have hneg : -(1 / (qx + 1)) ≤ 0 := neg_nonpos.mpr (by positivity)
            have hle : 1 / 2 ≤ 1 - t := le_of_lt h1mt_ge
            nlinarith
          have h2 : -(1 / (qx + 1)) * (1 / 2) = -(1 / (2 * (qx + 1))) := by
            field_simp [ne_of_gt (show 0 < qx + 1 by linarith)]
          linarith
        have hmul : -(1 / (qx + 1)) * qx ≤ t / (1 - t) * qx :=
          mul_le_mul_of_nonneg_right (le_of_lt hdiv) hqx_nn
        have hlt1 : qx / (qx + 1) < 1 := (div_lt_one (by linarith)).mpr (by linarith)
        have hneg_eq : -(1 / (qx + 1)) * qx = -(qx / (qx + 1)) := by ring
        linarith
      -- Factor out (1 - t) and apply general Matrix Determinant Lemma!
      have hfact : (1 - t) • M + t • rankOne (φ x)
          = (1 - t) • (M * (1 + Matrix.vecMulVec ((t / (1 - t)) • (M⁻¹ *ᵥ φ x)) (φ x))) := by
        rw [Matrix.mul_add, Matrix.mul_one, smul_add]
        congr 1
        ext i j
        simp only [Matrix.smul_apply, Matrix.mul_apply, rankOne, Matrix.vecMulVec_apply,
          Pi.smul_apply, smul_eq_mul]
        have hsum : ∑ k, M i k * (t / (1 - t) * (M⁻¹ *ᵥ φ x) k * φ x j)
            = t / (1 - t) * (∑ k, M i k * (M⁻¹ *ᵥ φ x) k) * φ x j := by
          rw [Finset.mul_sum, Finset.sum_mul]; refine Finset.sum_congr rfl fun k _ => by ring
        rw [hsum]
        have hmul : (M *ᵥ (M⁻¹ *ᵥ φ x)) i = φ x i := by
          rw [Matrix.mulVec_mulVec, posDef_mul_inv hM, Matrix.one_mulVec]
        have hmul' : ∑ k, M i k * (M⁻¹ *ᵥ φ x) k = φ x i := hmul
        rw [hmul']; field_simp [ne_of_gt h1mt]
      have hdet : ((1 - t) • M + t • rankOne (φ x)).det
          = (1 - t) ^ Fintype.card n * M.det * (1 + t / (1 - t) * qx) := by
        rw [hfact, Matrix.det_smul, Matrix.det_mul, matrix_det_lemma.1]
        have hdot : dotProduct (φ x) ((t / (1 - t)) • (M⁻¹ *ᵥ φ x)) = t / (1 - t) * qx := by
          rw [dotProduct_smul, smul_eq_mul]; rfl
        rw [hdot]; ring
      dsimp only [g]
      rw [hdet, Real.log_mul (ne_of_gt (mul_pos (pow_pos h1mt _) hM.det_pos)) (ne_of_gt harg_pos),
        Real.log_mul (ne_of_gt (pow_pos h1mt _)) (ne_of_gt hM.det_pos), Real.log_pow]
      dsimp only [d]; ring
    have hg_deriv : HasDerivAt g (qx - d) 0 := by
      have h1 : HasDerivAt (fun t : ℝ => Real.log (1 - t)) (-1) 0 := by
        have hsub : HasDerivAt (fun t : ℝ => 1 - t) (-1) 0 := by simpa using (hasDerivAt_id' (0 : ℝ)).const_sub 1
        simpa using hsub.log (by norm_num)
      have h2 : HasDerivAt (fun t : ℝ => t / (1 - t)) 1 0 := by
        have hsub : HasDerivAt (fun t : ℝ => 1 - t) (-1) 0 := by simpa using (hasDerivAt_id' (0 : ℝ)).const_sub 1
        simpa using HasDerivAt.fun_div (hasDerivAt_id' (0 : ℝ)) hsub (by norm_num)
      have h3 : HasDerivAt (fun t : ℝ => Real.log (1 + t / (1 - t) * qx)) qx 0 := by
        have ha : HasDerivAt (fun t : ℝ => 1 + t / (1 - t) * qx) qx 0 := by
          simpa using (h2.mul_const qx).const_add 1
        simpa using ha.log (by norm_num)
      have hsum := ((h1.const_mul d).const_add (Real.log M.det)).add h3
      convert hsum using 1; ring
    exact hg_deriv.congr_of_eventuallyEq hge_ev
  -- 3. Equivalence: D-optimal ↔ G-optimal!
  refine ⟨htrace_id, hexists_ge, hderiv, ?_⟩
  constructor
  · -- D-optimal → G-optimal: if q(x) > d, directional derivative at 0⁺ is strictly positive!
    intro hDopt x
    by_contra hgt
    push Not at hgt
    have hpos_d : 0 < quadForm M⁻¹ (φ x) (φ x) - d := sub_pos.mpr hgt
    have hslope := (hderiv x).tendsto_slope_zero_right
    have hev1 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0),
        0 < t⁻¹ • (Real.log ((1 - (0 + t)) • M + (0 + t) • rankOne (φ x)).det
          - Real.log ((1 - (0 : ℝ)) • M + (0 : ℝ) • rankOne (φ x)).det) :=
      hslope.eventually (Ioi_mem_nhds hpos_d)
    have hev2 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), t < (1 : ℝ) :=
      eventually_nhdsWithin_of_eventually_nhds (Iio_mem_nhds zero_lt_one)
    have hev3 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), (0 : ℝ) < t := self_mem_nhdsWithin
    have : Filter.NeBot (nhdsWithin (0 : ℝ) (Set.Ioi 0)) := nhdsWithin_Ioi_neBot le_rfl
    obtain ⟨t, hpos_sl, ht1, ht0⟩ := (hev1.and (hev2.and hev3)).exists
    simp only [zero_add, sub_zero, one_smul, zero_smul, add_zero, smul_eq_mul] at hpos_sl
    have hlog_gt : Real.log M.det < Real.log ((1 - t) • M + t • rankOne (φ x)).det := by
      have := mul_pos ht0 hpos_sl
      have hcancel : t * (t⁻¹ * (Real.log ((1 - t) • M + t • rankOne (φ x)).det - Real.log M.det))
          = Real.log ((1 - t) • M + t • rankOne (φ x)).det - Real.log M.det := by
        field_simp [ne_of_gt ht0]
      linarith
    -- Construct the convex-combination weight w'(y) = (1 - t) w(y) + t * (if y = x then 1 else 0)
    classical
    let w' : α → ℝ := fun y => (1 - t) * w y + if y = x then t else 0
    have hw'0 : ∀ y, 0 ≤ w' y := fun y => by
      dsimp only [w']; split_ifs
      · exact add_nonneg (mul_nonneg (by linarith) (hw0 y)) (le_of_lt ht0)
      · exact add_nonneg (mul_nonneg (by linarith) (hw0 y)) le_rfl
    have hw'1 : ∑ y, w' y = 1 := by
      dsimp only [w']
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, hw1, mul_one, Finset.sum_ite_eq']
      simp
    have hMw' : infoMatrix φ w' = (1 - t) • M + t • rankOne (φ x) := by
      dsimp only [M, w']; unfold infoMatrix
      simp_rw [add_smul, Finset.sum_add_distrib, mul_smul, ← Finset.smul_sum]
      congr 1
      rw [Finset.sum_eq_single x]
      · simp
      · intro y _ hyx; simp [hyx]
      · intro h; exact absurd (Finset.mem_univ x) h
    have hMw'_pd : (infoMatrix φ w').PosDef := by
      rw [hMw']
      exact (hM.smul (by linarith)).add_posSemidef
        ((rankOne_posSemidef (φ x)).smul (le_of_lt ht0))
    have hlog_le := Real.log_le_log hMw'_pd.det_pos (hDopt w' hw'0 hw'1 hMw'_pd)
    rw [hMw'] at hlog_le
    linarith
  · -- G-optimal → D-optimal via log(det M' / det M) ≤ tr(M⁻¹ M') - d ≤ 0!
    intro hGopt w' hw'0 hw'1 hM'
    have hlog := log_det_div_le_trace_sub hM hM'
    have htr_M' : (M⁻¹ * infoMatrix φ w').trace = ∑ x, w' x * quadForm M⁻¹ (φ x) (φ x) := by
      unfold infoMatrix; rw [Matrix.mul_sum, Matrix.trace_sum]
      refine Finset.sum_congr rfl fun x _ => by
        rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, trace_mul_rankOne]
    have htr_le : (M⁻¹ * infoMatrix φ w').trace ≤ d := by
      rw [htr_M']
      calc ∑ x, w' x * quadForm M⁻¹ (φ x) (φ x)
          ≤ ∑ x, w' x * d := Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (hGopt x) (hw'0 x)
        _ = d := by rw [← Finset.sum_mul, hw'1, one_mul]
    have hlog_le0 : Real.log ((infoMatrix φ w').det / M.det) ≤ 0 := by linarith
    have hdiv_le1 : (infoMatrix φ w').det / M.det ≤ 1 :=
      (Real.log_nonpos_iff (le_of_lt (div_pos hM'.det_pos hM.det_pos))).mp hlog_le0
    exact (div_le_one hM.det_pos).mp hdiv_le1

/-! ### Part 4: A-Optimality, D-Optimality and Trace Chain -/

/-- **Theorem 8 (A-opt / D-opt / trace chain, AM-GM on eigenvalues)**:
For every positive definite posterior precision matrix `Λ ≻ 0` on `ℝ^d` (`d = card n ≥ 1`):
`((1/d) tr(Λ))⁻¹ ≤ (det Λ)^(-(1/d)) ≤ (1/d) tr(Λ⁻¹)`. Equality cases are not stated. -/
theorem a_opt_d_opt_trace_chain {n : Type*} [Fintype n] [Nonempty n] [DecidableEq n]
    {Λ : Matrix n n ℝ} (hΛ : Λ.PosDef) :
    let d : ℝ := (Fintype.card n : ℝ)
    ((Λ.trace / d)⁻¹ ≤ Λ.det ^ (-(1 / d)))
      ∧ (Λ.det ^ (-(1 / d)) ≤ Λ⁻¹.trace / d) := by
  intro d
  have hd_pos : 0 < d := Nat.cast_pos.mpr Fintype.card_pos
  have hdet_pos : 0 < Λ.det := hΛ.det_pos
  have hΛinv : Λ⁻¹.PosDef := Matrix.posDef_inv_iff.mpr hΛ
  have htr_pos : 0 < Λ.trace := hΛ.trace_pos
  have htr_inv_pos : 0 < Λ⁻¹.trace := hΛinv.trace_pos
  have hpd_c1 : ((Λ.trace / d) • (1 : Matrix n n ℝ)).PosDef :=
    Matrix.PosDef.one.smul (div_pos htr_pos hd_pos)
  have h1 := log_det_div_le_trace_sub hpd_c1 hΛ
  have hdet_c1 : ((Λ.trace / d) • (1 : Matrix n n ℝ)).det = (Λ.trace / d) ^ Fintype.card n := by
    rw [Matrix.det_smul, Matrix.det_one, mul_one]
  have hinv_c1 : ((Λ.trace / d) • (1 : Matrix n n ℝ))⁻¹ = (d / Λ.trace) • (1 : Matrix n n ℝ) := by
    have hmul : ((d / Λ.trace) • (1 : Matrix n n ℝ)) * ((Λ.trace / d) • (1 : Matrix n n ℝ)) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
      have h1' : (d / Λ.trace) * (Λ.trace / d) = 1 := by field_simp [ne_of_gt hd_pos, ne_of_gt htr_pos]
      rw [h1', one_smul]
    calc ((Λ.trace / d) • (1 : Matrix n n ℝ))⁻¹
        = 1 * ((Λ.trace / d) • (1 : Matrix n n ℝ))⁻¹ := (Matrix.one_mul _).symm
      _ = ((d / Λ.trace) • (1 : Matrix n n ℝ)) * (((Λ.trace / d) • (1 : Matrix n n ℝ)) * ((Λ.trace / d) • (1 : Matrix n n ℝ))⁻¹) := by
          rw [← Matrix.mul_assoc, hmul]
      _ = (d / Λ.trace) • (1 : Matrix n n ℝ) := by rw [posDef_mul_inv hpd_c1, Matrix.mul_one]
  have htr_c1 : (((Λ.trace / d) • (1 : Matrix n n ℝ))⁻¹ * Λ).trace = d := by
    rw [hinv_c1, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul]
    field_simp [ne_of_gt htr_pos]
  rw [hdet_c1, htr_c1, sub_self] at h1
  have hdet_le_am : Λ.det ≤ (Λ.trace / d) ^ Fintype.card n := by
    have hdiv := (Real.log_nonpos_iff (le_of_lt (div_pos hdet_pos (pow_pos (div_pos htr_pos hd_pos) _)))).mp h1
    exact (div_le_one (pow_pos (div_pos htr_pos hd_pos) _)).mp hdiv
  have hlower : (Λ.trace / d)⁻¹ ≤ Λ.det ^ (-(1 / d)) := by
    have hrpow := Real.rpow_le_rpow (le_of_lt hdet_pos) hdet_le_am (by positivity : (0 : ℝ) ≤ 1 / d)
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt (div_pos htr_pos hd_pos)),
      mul_one_div_cancel (ne_of_gt hd_pos), Real.rpow_one] at hrpow
    rw [Real.rpow_neg (le_of_lt hdet_pos)]
    exact (inv_le_inv₀ (div_pos htr_pos hd_pos) (Real.rpow_pos_of_pos hdet_pos _)).mpr hrpow
  have hpd_c2 : ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ)).PosDef :=
    Matrix.PosDef.one.smul (div_pos htr_inv_pos hd_pos)
  have h2 := log_det_div_le_trace_sub hpd_c2 hΛinv
  have hdet_c2 : ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ)).det = (Λ⁻¹.trace / d) ^ Fintype.card n := by
    rw [Matrix.det_smul, Matrix.det_one, mul_one]
  have hinv_c2 : ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ))⁻¹ = (d / Λ⁻¹.trace) • (1 : Matrix n n ℝ) := by
    have hmul : ((d / Λ⁻¹.trace) • (1 : Matrix n n ℝ)) * ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ)) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
      have h1' : (d / Λ⁻¹.trace) * (Λ⁻¹.trace / d) = 1 := by field_simp [ne_of_gt hd_pos, ne_of_gt htr_inv_pos]
      rw [h1', one_smul]
    calc ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ))⁻¹
        = 1 * ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ))⁻¹ := (Matrix.one_mul _).symm
      _ = ((d / Λ⁻¹.trace) • (1 : Matrix n n ℝ)) * (((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ)) * ((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ))⁻¹) := by
          rw [← Matrix.mul_assoc, hmul]
      _ = (d / Λ⁻¹.trace) • (1 : Matrix n n ℝ) := by rw [posDef_mul_inv hpd_c2, Matrix.mul_one]
  have htr_c2 : (((Λ⁻¹.trace / d) • (1 : Matrix n n ℝ))⁻¹ * Λ⁻¹).trace = d := by
    rw [hinv_c2, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul]
    field_simp [ne_of_gt htr_inv_pos]
  rw [hdet_c2, htr_c2, sub_self] at h2
  have hdet_inv_le : Λ⁻¹.det ≤ (Λ⁻¹.trace / d) ^ Fintype.card n := by
    have hdiv := (Real.log_nonpos_iff (le_of_lt (div_pos hΛinv.det_pos (pow_pos (div_pos htr_inv_pos hd_pos) _)))).mp h2
    exact (div_le_one (pow_pos (div_pos htr_inv_pos hd_pos) _)).mp hdiv
  have hupper : Λ.det ^ (-(1 / d)) ≤ Λ⁻¹.trace / d := by
    have hrpow := Real.rpow_le_rpow (le_of_lt hΛinv.det_pos) hdet_inv_le (by positivity : (0 : ℝ) ≤ 1 / d)
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt (div_pos htr_inv_pos hd_pos)),
      mul_one_div_cancel (ne_of_gt hd_pos), Real.rpow_one] at hrpow
    have hdet_inv_eq : Λ⁻¹.det = Λ.det⁻¹ := by rw [Matrix.det_nonsing_inv, Ring.inverse_eq_inv']
    rw [hdet_inv_eq, Real.inv_rpow (le_of_lt hdet_pos), ← Real.rpow_neg (le_of_lt hdet_pos)] at hrpow
    exact hrpow
  exact ⟨hlower, hupper⟩

/-! ### Part 5: Nemhauser–Wolsey–Fisher Greedy Submodular Optimality Guarantee -/

/-- **Theorem 9 (Finite-`k` and universal `1 - 1/e` greedy submodular guarantee)**:
For any monotone submodular set function `f : Finset α → ℝ` with `f ∅ = 0` (such as Gaussian
mutual information, see `gaussian_mi_set_function_monotone_submodular`), any ground set `U`, any target subset `O ⊆ U`
of cardinality `k ≥ 1`, and any greedy sequence `S : ℕ → Finset α` with `S 0 = ∅` and
`S (t + 1) = insert (x t) (S t)` where `x t` attains the maximum marginal gain over `U`:
1. One-step contraction: `f O - f (S (t + 1)) ≤ (1 - 1 / k) * (f O - f (S t))`,
2. `m`-step ratio: `f (S m) ≥ (1 - (1 - 1 / k)^m) * f O`,
3. Universal `k`-step constant: `f (S k) ≥ (1 - Real.exp (-1)) * f O`. -/
theorem greedy_submodular_ratio {α : Type*} [DecidableEq α]
    (f : Finset α → ℝ) (hf0 : f ∅ = 0)
    (hmono : ∀ A B : Finset α, A ⊆ B → f A ≤ f B)
    (hsub : ∀ A B : Finset α, A ⊆ B → ∀ x : α,
      f (insert x B) - f B ≤ f (insert x A) - f A)
    (U O : Finset α) (hOU : O ⊆ U) (hk : 0 < O.card)
    (S : ℕ → Finset α) (hS0 : S 0 = ∅)
    (hgreedy : ∀ t : ℕ, ∀ x ∈ U, f (insert x (S t)) - f (S t) ≤ f (S (t + 1)) - f (S t)) :
    let k : ℝ := (O.card : ℝ)
    (∀ t : ℕ, f O - f (S (t + 1)) ≤ (1 - 1 / k) * (f O - f (S t)))
      ∧ (∀ m : ℕ, (1 - (1 - 1 / k) ^ m) * f O ≤ f (S m))
      ∧ ((1 - Real.exp (-1)) * f O ≤ f (S O.card)) := by
  intro k
  have hk_pos : 0 < k := Nat.cast_pos.mpr hk
  have hk_ge1 : (1 : ℝ) ≤ k := by
    dsimp only [k]; exact_mod_cast Nat.succ_le_of_lt hk
  have h1mk_nn : 0 ≤ 1 - 1 / k := by
    have : 1 / k ≤ 1 := (div_le_one hk_pos).mpr hk_ge1
    linarith
  -- Key telescoping lemma: f(S ∪ T) - f(S) ≤ ∑ x ∈ T, (f(insert x S) - f S)
  have htele : ∀ (A T : Finset α), f (A ∪ T) - f A ≤ ∑ x ∈ T, (f (insert x A) - f A) := by
    intro A T
    induction T using Finset.induction_on with
    | empty => simp
    | @insert a T ha ih =>
      rw [Finset.sum_insert ha, Finset.union_insert]
      have hsub_a := hsub A (A ∪ T) Finset.subset_union_left a
      linarith
  have hstep : ∀ t : ℕ, f O - f (S (t + 1)) ≤ (1 - 1 / k) * (f O - f (S t)) := by
    intro t
    have h1 : f O - f (S t) ≤ f (S t ∪ O) - f (S t) := by
      have := hmono O (S t ∪ O) Finset.subset_union_right
      linarith
    have h2 : f (S t ∪ O) - f (S t) ≤ ∑ x ∈ O, (f (insert x (S t)) - f (S t)) :=
      htele (S t) O
    have h3 : ∑ x ∈ O, (f (insert x (S t)) - f (S t))
        ≤ ∑ _x ∈ O, (f (S (t + 1)) - f (S t)) :=
      Finset.sum_le_sum fun x hx => hgreedy t x (hOU hx)
    rw [Finset.sum_const, nsmul_eq_mul] at h3
    have hgain : f O - f (S t) ≤ k * (f (S (t + 1)) - f (S t)) := le_trans h1 (le_trans h2 h3)
    have hdiv : (f O - f (S t)) / k ≤ f (S (t + 1)) - f (S t) := (div_le_iff₀ hk_pos).mpr (by linarith)
    have hident : (1 - 1 / k) * (f O - f (S t)) = (f O - f (S t)) - (f O - f (S t)) / k := by ring
    linarith
  have hpow : ∀ m : ℕ, f O - f (S m) ≤ (1 - 1 / k) ^ m * f O := by
    intro m
    induction m with
    | zero => rw [hS0, hf0, pow_zero, one_mul, sub_zero]
    | succ m ih =>
      calc f O - f (S (m + 1))
          ≤ (1 - 1 / k) * (f O - f (S m)) := hstep m
        _ ≤ (1 - 1 / k) * ((1 - 1 / k) ^ m * f O) := mul_le_mul_of_nonneg_left ih h1mk_nn
        _ = (1 - 1 / k) ^ (m + 1) * f O := by rw [pow_succ']; ring
  have hm_bound : ∀ m : ℕ, (1 - (1 - 1 / k) ^ m) * f O ≤ f (S m) := fun m => by
    have := hpow m
    linarith
  have hfO_nn : 0 ≤ f O := by
    have := hmono ∅ O (Finset.empty_subset O)
    linarith
  have hexp_bound : (1 - Real.exp (-1)) * f O ≤ f (S O.card) := by
    have h1 : 1 - 1 / k ≤ Real.exp (-(1 / k)) := by
      have := Real.add_one_le_exp (-(1 / k))
      linarith
    have h2 : (1 - 1 / k) ^ O.card ≤ (Real.exp (-(1 / k))) ^ O.card :=
      pow_le_pow_left₀ h1mk_nn h1 O.card
    have h3 : (Real.exp (-(1 / k))) ^ O.card = Real.exp (-1) := by
      rw [← Real.exp_nat_mul]
      congr 1
      dsimp only [k]
      field_simp [ne_of_gt hk_pos]
    rw [h3] at h2
    have h4 : (1 - Real.exp (-1)) * f O ≤ (1 - (1 - 1 / k) ^ O.card) * f O :=
      mul_le_mul_of_nonneg_right (by linarith) hfO_nn
    exact le_trans h4 (hm_bound O.card)
  exact ⟨hstep, hm_bound, hexp_bound⟩


/-! ### Part 6: Gaussian mutual information as a monotone submodular set function -/

/-- Precision matrix after observing the designs `v i`, `i ∈ S`: `A + ∑_{i ∈ S} v_i v_iᵀ`. -/
def precisionOf {ι n : Type*} [Fintype n] (A : Matrix n n ℝ) (v : ι → n → ℝ)
    (S : Finset ι) : Matrix n n ℝ :=
  A + ∑ i ∈ S, rankOne (v i)

/-- Gaussian mutual-information gain `½ ln (det(A + ∑_{i∈S} v_i v_iᵀ) / det A)` as a set
function of the index set `S`. -/
noncomputable def gaussianMI {ι n : Type*} [Fintype n] [DecidableEq n]
    (A : Matrix n n ℝ) (v : ι → n → ℝ) (S : Finset ι) : ℝ :=
  mutualInfoGain A (precisionOf A v S)

lemma precisionOf_empty {ι n : Type*} [Fintype n] (A : Matrix n n ℝ) (v : ι → n → ℝ) :
    precisionOf A v ∅ = A := by
  simp [precisionOf]

lemma precisionOf_insert {ι n : Type*} [Fintype n] [DecidableEq ι] (A : Matrix n n ℝ)
    (v : ι → n → ℝ) {S : Finset ι} {x : ι} (hx : x ∉ S) :
    precisionOf A v (insert x S) = precisionOf A v S + rankOne (v x) := by
  simp only [precisionOf, Finset.sum_insert hx]
  abel

lemma precisionOf_posDef {ι n : Type*} [Fintype n] [DecidableEq ι] {A : Matrix n n ℝ}
    (hA : A.PosDef) (v : ι → n → ℝ) (S : Finset ι) : (precisionOf A v S).PosDef := by
  induction S using Finset.induction_on with
  | empty => rw [precisionOf_empty]; exact hA
  | insert a S ha ih =>
    rw [precisionOf_insert A v ha]
    exact posDef_add_rankOne ih (v a)

/-- Marginal gain of a new design `x ∉ S`: `½ ln (1 + v_xᵀ (A + ∑_S v v ᵀ)⁻¹ v_x)`. -/
lemma gaussianMI_insert {ι n : Type*} [Fintype n] [DecidableEq n] [DecidableEq ι]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v : ι → n → ℝ) {S : Finset ι} {x : ι} (hx : x ∉ S) :
    gaussianMI A v (insert x S)
      = gaussianMI A v S
        + (1 / 2 : ℝ) * Real.log (1 + quadForm (precisionOf A v S)⁻¹ (v x) (v x)) := by
  have hP := precisionOf_posDef hA v S
  have hdet := (matrix_det_lemma.2 hP (v x)).1
  have hq : 0 ≤ quadForm (precisionOf A v S)⁻¹ (v x) (v x) :=
    posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr hP) _
  have hdA : 0 < A.det := hA.det_pos
  have hdP : 0 < (precisionOf A v S).det := hP.det_pos
  unfold gaussianMI mutualInfoGain
  rw [precisionOf_insert A v hx, hdet]
  have hsplit : (precisionOf A v S).det * (1 + quadForm (precisionOf A v S)⁻¹ (v x) (v x))
      / A.det = (precisionOf A v S).det / A.det
        * (1 + quadForm (precisionOf A v S)⁻¹ (v x) (v x)) := by ring
  rw [hsplit, Real.log_mul (ne_of_gt (div_pos hdP hdA)) (ne_of_gt (by linarith))]
  ring

/-- Adding designs only lowers the quadratic form of the inverse precision. -/
lemma quadForm_inv_precisionOf_anti {ι n : Type*} [Fintype n] [DecidableEq n] [DecidableEq ι]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v : ι → n → ℝ) (S : Finset ι) (u : n → ℝ) :
    ∀ D : Finset ι, Disjoint S D →
      quadForm (precisionOf A v (S ∪ D))⁻¹ u u ≤ quadForm (precisionOf A v S)⁻¹ u u := by
  intro D
  induction D using Finset.induction_on with
  | empty => intro _; simp
  | insert a D ha ih =>
    intro hdisj
    have hdisj' : Disjoint S D := Finset.disjoint_of_subset_right (Finset.subset_insert _ _) hdisj
    have haS : a ∉ S := fun h => Finset.disjoint_left.mp hdisj h (Finset.mem_insert_self a D)
    have haSD : a ∉ S ∪ D := by simp [haS, ha]
    rw [Finset.union_insert, precisionOf_insert A v haSD]
    have hP := precisionOf_posDef hA v (S ∪ D)
    have := (sherman_morrison_update hP (v a) u).2.2
    linarith [ih hdisj']

lemma gaussianMI_mono_union {ι n : Type*} [Fintype n] [DecidableEq n] [DecidableEq ι]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v : ι → n → ℝ) (S : Finset ι) :
    ∀ D : Finset ι, Disjoint S D → gaussianMI A v S ≤ gaussianMI A v (S ∪ D) := by
  intro D
  induction D using Finset.induction_on with
  | empty => intro _; simp
  | insert a D ha ih =>
    intro hdisj
    have hdisj' : Disjoint S D := Finset.disjoint_of_subset_right (Finset.subset_insert _ _) hdisj
    have haS : a ∉ S := fun h => Finset.disjoint_left.mp hdisj h (Finset.mem_insert_self a D)
    have haSD : a ∉ S ∪ D := by simp [haS, ha]
    rw [Finset.union_insert, gaussianMI_insert hA v haSD]
    have hq : 0 ≤ quadForm (precisionOf A v (S ∪ D))⁻¹ (v a) (v a) :=
      posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr (precisionOf_posDef hA v _)) _
    have hlog : 0 ≤ Real.log (1 + quadForm (precisionOf A v (S ∪ D))⁻¹ (v a) (v a)) :=
      Real.log_nonneg (by linarith)
    linarith [ih hdisj']

/-- **Theorem 3' (Gaussian mutual information is a normalized monotone submodular set
function)**: For `A ≻ 0` and a finite family of designs `v : ι → ℝⁿ`, the set function
`S ↦ gaussianMI A v S = ½ ln (det(A + ∑_{i∈S} v_i v_iᵀ) / det A)` on finite subsets of `ι`
satisfies `f ∅ = 0`, monotonicity `S ⊆ T → f S ≤ f T`, and diminishing returns
`S ⊆ T → f (insert x T) - f T ≤ f (insert x S) - f S` for every `x`. This is exactly the
hypothesis shape of `greedy_submodular_ratio`. (Known for Gaussian processes: Srinivas et al. 2012,
§2 and §5.1, citing Krause–Guestrin 2005; greedy step: Nemhauser et al. 1978.) -/
theorem gaussian_mi_set_function_monotone_submodular {ι n : Type*} [Fintype n] [DecidableEq n]
    [DecidableEq ι] {A : Matrix n n ℝ} (hA : A.PosDef) (v : ι → n → ℝ) :
    gaussianMI A v ∅ = 0
      ∧ (∀ S T : Finset ι, S ⊆ T → gaussianMI A v S ≤ gaussianMI A v T)
      ∧ (∀ S T : Finset ι, S ⊆ T → ∀ x : ι,
          gaussianMI A v (insert x T) - gaussianMI A v T
            ≤ gaussianMI A v (insert x S) - gaussianMI A v S) := by
  have h0 : gaussianMI A v ∅ = 0 := by
    unfold gaussianMI mutualInfoGain
    rw [precisionOf_empty, div_self (ne_of_gt hA.det_pos), Real.log_one, mul_zero]
  have hmono : ∀ S T : Finset ι, S ⊆ T → gaussianMI A v S ≤ gaussianMI A v T := by
    intro S T hST
    have := gaussianMI_mono_union hA v S (T \ S) Finset.disjoint_sdiff
    rwa [Finset.union_sdiff_of_subset hST] at this
  refine ⟨h0, hmono, fun S T hST x => ?_⟩
  by_cases hxT : x ∈ T
  · rw [Finset.insert_eq_of_mem hxT, sub_self]
    linarith [hmono S (insert x S) (Finset.subset_insert _ _)]
  · have hxS : x ∉ S := fun h => hxT (hST h)
    rw [gaussianMI_insert hA v hxT, gaussianMI_insert hA v hxS]
    have hanti := quadForm_inv_precisionOf_anti hA v S (v x) (T \ S) Finset.disjoint_sdiff
    rw [Finset.union_sdiff_of_subset hST] at hanti
    have hq : 0 ≤ quadForm (precisionOf A v T)⁻¹ (v x) (v x) :=
      posDef_quadForm_nonneg (Matrix.posDef_inv_iff.mpr (precisionOf_posDef hA v T)) _
    have hlog := Real.log_le_log (by linarith) (by linarith : 1 + quadForm (precisionOf A v T)⁻¹ (v x) (v x)
      ≤ 1 + quadForm (precisionOf A v S)⁻¹ (v x) (v x))
    linarith

/-- **Corollary (greedy guarantee for Gaussian mutual information)**: the finite-`k` and
`1 - 1/e` greedy guarantees of `greedy_submodular_ratio` hold for `f = gaussianMI A v`, i.e.
for greedy selection of designs maximising the mutual-information gain over a candidate set. -/
theorem greedy_gaussian_mi_ratio {ι n : Type*} [Fintype n] [DecidableEq n] [DecidableEq ι]
    {A : Matrix n n ℝ} (hA : A.PosDef) (v : ι → n → ℝ)
    (U O : Finset ι) (hOU : O ⊆ U) (hk : 0 < O.card)
    (S : ℕ → Finset ι) (hS0 : S 0 = ∅)
    (hgreedy : ∀ t : ℕ, ∀ x ∈ U,
      gaussianMI A v (insert x (S t)) - gaussianMI A v (S t)
        ≤ gaussianMI A v (S (t + 1)) - gaussianMI A v (S t)) :
    let k : ℝ := (O.card : ℝ)
    (∀ t : ℕ, gaussianMI A v O - gaussianMI A v (S (t + 1))
        ≤ (1 - 1 / k) * (gaussianMI A v O - gaussianMI A v (S t)))
      ∧ (∀ m : ℕ, (1 - (1 - 1 / k) ^ m) * gaussianMI A v O ≤ gaussianMI A v (S m))
      ∧ ((1 - Real.exp (-1)) * gaussianMI A v O ≤ gaussianMI A v (S O.card)) := by
  obtain ⟨h0, hmono, hsub⟩ := gaussian_mi_set_function_monotone_submodular hA v
  exact greedy_submodular_ratio (gaussianMI A v) h0 hmono
    (fun S T hST x => hsub S T hST x) U O hOU hk S hS0 hgreedy

/-! ### Part 7: Existence of a D-optimal design -/

/-- The design information matrix is positive semidefinite for nonnegative weights. -/
lemma infoMatrix_posSemidef {α n : Type*} [Fintype α] [Fintype n] (φ : α → n → ℝ)
    {w : α → ℝ} (hw : ∀ x, 0 ≤ w x) : (infoMatrix φ w).PosSemidef := by
  unfold infoMatrix
  exact Matrix.posSemidef_sum _ fun x _ => (rankOne_posSemidef (φ x)).smul (hw x)

lemma infoMatrix_continuous {α n : Type*} [Fintype α] [Fintype n] (φ : α → n → ℝ) :
    Continuous (fun w : α → ℝ => infoMatrix φ w) := by
  unfold infoMatrix
  exact continuous_finsetSum _ fun x _ => (continuous_apply x).smul continuous_const

/-- **Theorem 7' (Existence of a D-optimal design)**: Let `φ : α → ℝⁿ` on a finite nonempty
design space. If some design on the simplex has positive definite information matrix, then there
is a design `w*` on the simplex with `M(w*) ≻ 0` that maximises `det M(w)` over **all** designs
`w` on the simplex. Together with `kiefer_wolfowitz_equiv` this gives a D-optimal design whose
maximal prediction variance equals `d`. -/
theorem exists_d_optimal_design {α n : Type*} [Fintype α] [Nonempty α] [Fintype n]
    [DecidableEq n] (φ : α → n → ℝ)
    (hspan : ∃ w₀ : α → ℝ, (∀ x, 0 ≤ w₀ x) ∧ ∑ x, w₀ x = 1 ∧ (infoMatrix φ w₀).PosDef) :
    ∃ w : α → ℝ, (∀ x, 0 ≤ w x) ∧ ∑ x, w x = 1 ∧ (infoMatrix φ w).PosDef
      ∧ ∀ w' : α → ℝ, (∀ y, 0 ≤ w' y) → ∑ y, w' y = 1 →
          (infoMatrix φ w').det ≤ (infoMatrix φ w).det := by
  obtain ⟨w₀, hw₀0, hw₀1, hw₀pd⟩ := hspan
  let K : Set (α → ℝ) := {w | (∀ x, 0 ≤ w x) ∧ ∑ x, w x = 1}
  have hclosed : IsClosed K := by
    have hK : K = (⋂ x, {f : α → ℝ | 0 ≤ f x}) ∩ {f | ∑ x, f x = 1} := by
      ext f; simp [K]
    rw [hK]
    exact (isClosed_iInter fun i => isClosed_le continuous_const (continuous_apply i)).inter
      (isClosed_eq (continuous_finsetSum _ fun i _ => continuous_apply i) continuous_const)
  have hsub : K ⊆ Set.pi Set.univ (fun _ => Set.Icc (0 : ℝ) 1) := by
    intro w hw i _
    refine ⟨hw.1 i, ?_⟩
    calc w i ≤ ∑ x, w x := Finset.single_le_sum (fun x _ => hw.1 x) (Finset.mem_univ i)
      _ = 1 := hw.2
  have hcompact : IsCompact K :=
    IsCompact.of_isClosed_subset (isCompact_univ_pi fun _ => isCompact_Icc) hclosed hsub
  have hne : K.Nonempty := ⟨w₀, hw₀0, hw₀1⟩
  have hcont : Continuous (fun w : α → ℝ => (infoMatrix φ w).det) :=
    ((infoMatrix_continuous φ).matrix_det)
  obtain ⟨w, hwK, hwmax⟩ := hcompact.exists_isMaxOn hne hcont.continuousOn
  have hdet_ge : (infoMatrix φ w₀).det ≤ (infoMatrix φ w).det :=
    isMaxOn_iff.mp hwmax w₀ ⟨hw₀0, hw₀1⟩
  have hdet_pos : 0 < (infoMatrix φ w).det := lt_of_lt_of_le hw₀pd.det_pos hdet_ge
  have hpsd : (infoMatrix φ w).PosSemidef := infoMatrix_posSemidef φ hwK.1
  refine ⟨w, hwK.1, hwK.2, hpsd.posDef_iff_det_ne_zero.mpr (ne_of_gt hdet_pos), ?_⟩
  intro w' hw'0 hw'1
  exact isMaxOn_iff.mp hwmax w' ⟨hw'0, hw'1⟩

end Solved.Stats.Design
