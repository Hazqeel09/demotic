import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Analysis.Convex.Jensen

/-!
# Kinetic-energy floor for straight paths, conditional-mean decompositions, 1D monotone coupling

Finite-dimensional statements underlying flow matching (Lipman et al. 2023) and rectified flow
(Liu, Gong and Liu 2023). Nothing here formalizes the continuous Benamou-Brenier formulation,
the flow-matching marginal vector field, or the reflow procedure.
1. `kinetic_energy_floor`: for increments `v_k` with sum `D`, `N ∑‖v_k‖² = ‖D‖² + N ∑‖v_k - D/N‖²`;
   hence `‖D‖² ≤ N ∑‖v_k‖²` with equality iff all increments equal `D/N` (discrete Jensen/
   Cauchy-Schwarz: constant-velocity paths minimize discrete kinetic energy for fixed endpoints).
2. `conditional_mean_energy_decomposition`: `∑ w_i‖v_i‖² = ‖v̄‖² + ∑ w_i‖v_i - v̄‖²`
   (bias-variance identity); equality `‖v̄‖² = ∑ w_i‖v_i‖²` iff `v_i = v̄` on the support.
3. `conditional_mean_convex_cost_le`: Jensen, `c(v̄) ≤ ∑ w_i c(v_i)` for convex `c`
   (the one-step inequality behind Liu et al. 2023, Thm 3.5; the reflow theorem itself is not
   formalized).
4. `mean_velocity_error_le`: `‖N⁻¹ ∑ v_k - v₀‖ ≤ N⁻¹ ∑ ‖v_k - v₀‖`.
5. `monotone_coupling_optimal`: for `x, y : Fin n → ℝ` with `Monovary x y` and any permutation `σ`,
   `∑ (x_i - y_i)² ≤ ∑ (x_i - y_{σ i})²`; `two_point_crossing_penalty` is the `n = 2` identity.
6. `conditional_loss_decomposition`, `conditional_loss_minimizer_unique`: pointwise finite
   version of the Lipman et al. 2023 (Thm 2) computation:
   `∑ w_i‖u - v_i‖² = ‖u - v̄‖² + ∑ w_i‖v_i - v̄‖²`, and the loss is minimized exactly at `u = v̄`.
-/

namespace Formal.Physics.FlowMatching

open scoped BigOperators

/-- **Theorem 1 (discrete kinetic-energy floor).**
For `N ≥ 1` velocity steps `v : Fin N → E` in a real inner product space with net displacement
`D = ∑ k, v k` and mean step `vbar = ((N : ℝ)⁻¹) • D`:
`(N : ℝ) * ∑ k, ‖v k‖^2 = ‖D‖^2 + (N : ℝ) * ∑ k, ‖v k - vbar‖^2`,
hence `‖D‖^2 ≤ (N : ℝ) * ∑ k, ‖v k‖^2`. -/
theorem kinetic_energy_floor {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (v : Fin N → E) :
    let D : E := ∑ k : Fin N, v k
    let vbar : E := ((N : ℝ)⁻¹) • D
    (N : ℝ) * (∑ k : Fin N, ‖v k‖ ^ 2) = ‖D‖ ^ 2 + (N : ℝ) * (∑ k : Fin N, ‖v k - vbar‖ ^ 2) ∧
      ‖D‖ ^ 2 ≤ (N : ℝ) * (∑ k : Fin N, ‖v k‖ ^ 2) := by
  intro D vbar
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  have hsum_zero : ∑ k : Fin N, (v k - vbar) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, ← Nat.cast_smul_eq_nsmul ℝ]
    change D - (N : ℝ) • (((N : ℝ)⁻¹) • D) = 0
    rw [smul_smul, mul_inv_cancel₀ hNne, one_smul, sub_self]
  have hvbar_norm : (N : ℝ) * ‖vbar‖ ^ 2 = ‖D‖ ^ 2 / (N : ℝ) := by
    dsimp [vbar]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hNpos)]
    field_simp [hNne]
  have hpyth : (∑ k : Fin N, ‖v k‖ ^ 2) =
      (∑ k : Fin N, ‖v k - vbar‖ ^ 2) + (N : ℝ) * ‖vbar‖ ^ 2 := by
    have hpt : ∀ k : Fin N,
        ‖v k‖ ^ 2 = ‖v k - vbar‖ ^ 2 + 2 * inner ℝ (v k - vbar) vbar + ‖vbar‖ ^ 2 := by
      intro k
      have heq : v k = (v k - vbar) + vbar := by abel
      conv_lhs => rw [heq]
      rw [norm_add_sq_real]
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, ← sum_inner, hsum_zero,
      inner_zero_left, mul_zero, add_zero, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  have hid : (N : ℝ) * (∑ k : Fin N, ‖v k‖ ^ 2) =
      ‖D‖ ^ 2 + (N : ℝ) * (∑ k : Fin N, ‖v k - vbar‖ ^ 2) := by
    rw [hpyth, mul_add, hvbar_norm]
    have hcancel : (N : ℝ) * (‖D‖ ^ 2 / (N : ℝ)) = ‖D‖ ^ 2 := mul_div_cancel₀ _ hNne
    linarith
  have hnn : 0 ≤ (N : ℝ) * (∑ k : Fin N, ‖v k - vbar‖ ^ 2) :=
    mul_nonneg (le_of_lt hNpos) (Finset.sum_nonneg fun k _ => sq_nonneg _)
  exact ⟨hid, by linarith⟩

/-- Equality case of Theorem 1: `‖D‖² = N ∑‖v k‖²` iff every increment equals the mean `D/N`. -/
theorem kinetic_energy_floor_eq_iff {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (v : Fin N → E) :
    ‖∑ k : Fin N, v k‖ ^ 2 = (N : ℝ) * (∑ k : Fin N, ‖v k‖ ^ 2) ↔
      ∀ k : Fin N, v k = ((N : ℝ)⁻¹) • ∑ j : Fin N, v j := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hid := (kinetic_energy_floor hN v).1
  constructor
  · intro h
    have hz : (N : ℝ) * (∑ k : Fin N, ‖v k - ((N : ℝ)⁻¹) • ∑ j : Fin N, v j‖ ^ 2) = 0 := by
      linarith
    have hz2 : ∑ k : Fin N, ‖v k - ((N : ℝ)⁻¹) • ∑ j : Fin N, v j‖ ^ 2 = 0 := by
      rcases mul_eq_zero.mp hz with h0 | h0
      · exact absurd h0 (ne_of_gt hNpos)
      · exact h0
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg _)).mp hz2
    intro k
    have hk := this k (Finset.mem_univ k)
    have : ‖v k - ((N : ℝ)⁻¹) • ∑ j : Fin N, v j‖ = 0 := by
      simpa using hk
    exact sub_eq_zero.mp (norm_eq_zero.mp this)
  · intro h
    have : ∑ k : Fin N, ‖v k - ((N : ℝ)⁻¹) • ∑ j : Fin N, v j‖ ^ 2 = 0 :=
      Finset.sum_eq_zero fun k _ => by rw [h k]; simp [← h k]
    rw [this, mul_zero, add_zero] at hid
    exact hid.symm

/-- **Theorem 2 (conditional-mean energy decomposition).**
For weights `w : Fin M → ℝ` (`0 ≤ w i`, `∑ w i = 1`) and conditional displacements `v : Fin M → E`
with conditional mean `vbar = ∑ i, w i • v i`:
`∑ i, w i * ‖v i‖^2 = ‖vbar‖^2 + ∑ i, w i * ‖v i - vbar‖^2`,
hence `‖vbar‖^2 ≤ ∑ i, w i * ‖v i‖^2`. -/
theorem conditional_mean_energy_decomposition {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {M : ℕ} (w : Fin M → ℝ) (v : Fin M → E)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    let vbar : E := ∑ i : Fin M, w i • v i
    (∑ i : Fin M, w i * ‖v i‖ ^ 2) = ‖vbar‖ ^ 2 + ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 ∧
      ‖vbar‖ ^ 2 ≤ ∑ i : Fin M, w i * ‖v i‖ ^ 2 := by
  intro vbar
  have hzero : ∑ i : Fin M, w i • (v i - vbar) = 0 := by
    simp_rw [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hsum, one_smul]
    exact sub_self vbar
  have hid : (∑ i : Fin M, w i * ‖v i‖ ^ 2) = ‖vbar‖ ^ 2 + ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 := by
    have hpt : ∀ i : Fin M,
        w i * ‖v i‖ ^ 2 = w i * ‖v i - vbar‖ ^ 2 + 2 * inner ℝ (w i • (v i - vbar)) vbar + w i * ‖vbar‖ ^ 2 := by
      intro i
      have heq : v i = (v i - vbar) + vbar := by abel
      conv_lhs => rw [heq]
      rw [norm_add_sq_real, real_inner_smul_left]
      ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, ← sum_inner, hzero,
      inner_zero_left, mul_zero, add_zero, ← Finset.sum_mul, hsum, one_mul]
    ring
  have hnn : 0 ≤ ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  exact ⟨hid, by linarith⟩

/-- **Theorem 4 (mean-velocity error bound).**
For `N ≥ 1` velocity evaluations `v : Fin N → E` along an ODE path:
`‖((N : ℝ)⁻¹ • ∑ k, v k) - v₀‖ ≤ (N : ℝ)⁻¹ * ∑ k, ‖v k - v₀‖`,
which vanishes identically when `∀ k, v k = v₀` . -/
theorem mean_velocity_error_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (v : Fin N → E) (v₀ : E) :
    ‖((N : ℝ)⁻¹) • (∑ k : Fin N, v k) - v₀‖ ≤ ((N : ℝ)⁻¹) * ∑ k : Fin N, ‖v k - v₀‖ ∧
      ((∀ k : Fin N, v k = v₀) → ‖((N : ℝ)⁻¹) • (∑ k : Fin N, v k) - v₀‖ = 0) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  have hrewrite : ((N : ℝ)⁻¹) • (∑ k : Fin N, v k) - v₀ = ((N : ℝ)⁻¹) • ∑ k : Fin N, (v k - v₀) := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
      smul_sub, smul_smul, inv_mul_cancel₀ hNne, one_smul]
  have hbound : ‖((N : ℝ)⁻¹) • (∑ k : Fin N, v k) - v₀‖ ≤ ((N : ℝ)⁻¹) * ∑ k : Fin N, ‖v k - v₀‖ := by
    rw [hrewrite, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hNpos)]
    exact mul_le_mul_of_nonneg_left (norm_sum_le _ _) (le_of_lt (inv_pos.mpr hNpos))
  refine ⟨hbound, ?_⟩
  intro hconst
  rw [hrewrite]
  have hsum0 : ∑ k : Fin N, (v k - v₀) = 0 := Finset.sum_eq_zero fun k _ => by rw [hconst k, sub_self]
  rw [hsum0, smul_zero, norm_zero]

/-- **Theorem 5b (two-point crossing penalty).**
For `x₀ < x₁` and `y₀ < y₁`, the non-crossing pairing costs strictly less than the crossing pairing, the difference being `2 * (x₁ - x₀) * (y₁ - y₀)`:
`((x₀ - y₁)^2 + (x₁ - y₀)^2) - ((x₀ - y₀)^2 + (x₁ - y₁)^2) = 2 * (x₁ - x₀) * (y₁ - y₀) > 0`. -/
theorem two_point_crossing_penalty {x₀ x₁ y₀ y₁ : ℝ} (hx : x₀ < x₁) (hy : y₀ < y₁) :
    ((x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2) - ((x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2) =
      2 * (x₁ - x₀) * (y₁ - y₀) ∧
    (x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2 < (x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2 := by
  have hid : ((x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2) - ((x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2) =
      2 * (x₁ - x₀) * (y₁ - y₀) := by ring
  have hpos : 0 < 2 * (x₁ - x₀) * (y₁ - y₀) := by nlinarith
  exact ⟨hid, by linarith⟩

/-- **Theorem 6 (conditional loss decomposition).**
For any learned vector field `u : E` and conditional target velocities `v : Fin M → E` with
weights `w : Fin M → ℝ` (`0 ≤ w i`, `∑ w i = 1`, `vbar = ∑ i, w i • v i`):
`∑ i, w i * ‖u - v i‖^2 = ‖u - vbar‖^2 + ∑ i, w i * ‖v i - vbar‖^2`,
proving identical global minimizer `u* = vbar` with a `u`-independent constant offset. -/
theorem conditional_loss_decomposition {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {M : ℕ} (w : Fin M → ℝ) (v : Fin M → E) (u : E)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    let vbar : E := ∑ i : Fin M, w i • v i
    (∑ i : Fin M, w i * ‖u - v i‖ ^ 2) =
      ‖u - vbar‖ ^ 2 + ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 ∧
    (∑ i : Fin M, w i * ‖vbar - v i‖ ^ 2) ≤ ∑ i : Fin M, w i * ‖u - v i‖ ^ 2 := by
  intro vbar
  have hzero : ∑ i : Fin M, w i • (vbar - v i) = 0 := by
    simp_rw [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hsum, one_smul]
    exact sub_self vbar
  have hid : (∑ i : Fin M, w i * ‖u - v i‖ ^ 2) =
      ‖u - vbar‖ ^ 2 + ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 := by
    have hpt : ∀ i : Fin M,
        w i * ‖u - v i‖ ^ 2 =
          w i * ‖u - vbar‖ ^ 2 + 2 * inner ℝ (u - vbar) (w i • (vbar - v i)) + w i * ‖v i - vbar‖ ^ 2 := by
      intro i
      have heq : u - v i = (u - vbar) + (vbar - v i) := by abel
      conv_lhs => rw [heq]
      rw [norm_add_sq_real, norm_sub_rev vbar (v i), real_inner_smul_right]
      ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, ← inner_sum, hzero,
      inner_zero_right, mul_zero, add_zero, ← Finset.sum_mul, hsum, one_mul]
  have hvbar_eq : (∑ i : Fin M, w i * ‖vbar - v i‖ ^ 2) = ∑ i : Fin M, w i * ‖v i - vbar‖ ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [norm_sub_rev]
  have _ := hw
  exact ⟨hid, by rw [hid, hvbar_eq]; linarith [sq_nonneg ‖u - vbar‖]⟩

/-- Equality case of Theorem 2: `‖v̄‖² = ∑ w i ‖v i‖²` iff `v i = v̄` whenever `0 < w i`. -/
theorem conditional_mean_energy_eq_iff {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {M : ℕ} (w : Fin M → ℝ) (v : Fin M → E)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    ‖∑ i : Fin M, w i • v i‖ ^ 2 = ∑ i : Fin M, w i * ‖v i‖ ^ 2 ↔
      ∀ i : Fin M, 0 < w i → v i = ∑ j : Fin M, w j • v j := by
  have hid := (conditional_mean_energy_decomposition w v hw hsum).1
  constructor
  · intro h
    have hz : ∑ i : Fin M, w i * ‖v i - ∑ j : Fin M, w j • v j‖ ^ 2 = 0 := by linarith
    have := (Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => mul_nonneg (hw i) (sq_nonneg _))).mp hz
    intro i hi
    have h0 := this i (Finset.mem_univ i)
    have h1 : ‖v i - ∑ j : Fin M, w j • v j‖ ^ 2 = 0 := by
      rcases mul_eq_zero.mp h0 with h2 | h2
      · exact absurd h2 (ne_of_gt hi)
      · exact h2
    exact sub_eq_zero.mp (norm_eq_zero.mp (by simpa using h1))
  · intro h
    have hz : ∑ i : Fin M, w i * ‖v i - ∑ j : Fin M, w j • v j‖ ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      rcases (hw i).eq_or_lt with h0 | h0
      · rw [← h0]; ring
      · rw [← h i h0]; simp
    linarith

/-- **Theorem 3 (Jensen step for conditional means).** For a convex cost `c : E → ℝ` and
probability weights `w`, `c (∑ w i • v i) ≤ ∑ w i * c (v i)`. -/
theorem conditional_mean_convex_cost_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {M : ℕ} (w : Fin M → ℝ) (v : Fin M → E) (c : E → ℝ)
    (hc : ConvexOn ℝ Set.univ c)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    c (∑ i : Fin M, w i • v i) ≤ ∑ i : Fin M, w i * c (v i) := by
  have := hc.map_sum_le (t := Finset.univ) (w := w) (p := v) (fun i _ => hw i) hsum
    (fun i _ => Set.mem_univ _)
  simpa [smul_eq_mul] using this

/-- **Theorem 5 (sorted matching minimizes 1D quadratic cost).** If `x` and `y` monovary
(`y i < y j → x i ≤ x j`; i.e. the pairing `i ↦ i` is monotone), then for every permutation `σ`,
`∑ (x i - y i)² ≤ ∑ (x i - y (σ i))²` (cf. Santambrogio 2015, Sec. 2.2; rearrangement inequality). -/
theorem monotone_coupling_optimal {n : ℕ} (x y : Fin n → ℝ) (hxy : Monovary x y)
    (σ : Equiv.Perm (Fin n)) :
    ∑ i : Fin n, (x i - y i) ^ 2 ≤ ∑ i : Fin n, (x i - y (σ i)) ^ 2 := by
  have hr := hxy.sum_mul_comp_perm_le_sum_mul (σ := σ)
  have hperm : ∑ i : Fin n, (y (σ i)) ^ 2 = ∑ i : Fin n, (y i) ^ 2 :=
    Equiv.sum_comp σ (fun i => (y i) ^ 2)
  have e1 : ∑ i : Fin n, (x i - y i) ^ 2 =
      ∑ i : Fin n, (x i) ^ 2 - 2 * ∑ i : Fin n, x i * y i + ∑ i : Fin n, (y i) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ i : Fin n, (x i - y (σ i)) ^ 2 =
      ∑ i : Fin n, (x i) ^ 2 - 2 * ∑ i : Fin n, x i * y (σ i) + ∑ i : Fin n, (y (σ i)) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, e2, hperm]
  linarith

/-- **Theorem 6b (unique minimizer).** For probability weights, `u ↦ ∑ w i ‖u - v i‖²` is minimized
exactly at `u = v̄` when `u` ranges over `E`: the loss equals the minimum iff `u = v̄`. -/
theorem conditional_loss_minimizer_unique {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {M : ℕ} (w : Fin M → ℝ) (v : Fin M → E) (u : E)
    (hw : ∀ i : Fin M, 0 ≤ w i) (hsum : ∑ i : Fin M, w i = 1) :
    (∑ i : Fin M, w i * ‖u - v i‖ ^ 2 = ∑ i : Fin M, w i * ‖(∑ j : Fin M, w j • v j) - v i‖ ^ 2) ↔
      u = ∑ j : Fin M, w j • v j := by
  have hd := (conditional_loss_decomposition w v u hw hsum).1
  have hv : (∑ i : Fin M, w i * ‖(∑ j : Fin M, w j • v j) - v i‖ ^ 2) =
      ∑ i : Fin M, w i * ‖v i - ∑ j : Fin M, w j • v j‖ ^ 2 :=
    Finset.sum_congr rfl fun i _ => by rw [norm_sub_rev]
  rw [hd, hv]
  constructor
  · intro h
    have : ‖u - ∑ j : Fin M, w j • v j‖ ^ 2 = 0 := by linarith
    exact sub_eq_zero.mp (norm_eq_zero.mp (by simpa using this))
  · intro h; rw [h]; simp

end Formal.Physics.FlowMatching
