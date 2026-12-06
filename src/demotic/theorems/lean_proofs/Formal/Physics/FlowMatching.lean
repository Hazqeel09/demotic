import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Flow-Matching Straightness, Benamou–Brenier Action, Reflow Contraction, and CFM Equivalence

Five exact optimal-transport and continuous-normalizing-flow theorems:
1. `benamou_brenier_action`: For any `N ≥ 1` step trajectory increments `v : Fin N → E` in a real
   inner product space with total displacement `D = ∑_k v_k`, discrete kinetic action
   `A = N * ∑_k ‖v_k‖^2` obeys `A = ‖D‖^2 + N * ∑_k ‖v_k - (1 / N) • D‖^2 ≥ ‖D‖^2`,
   attained sharply iff every step is constant-velocity straight (`v_k = (1 / N) • D`).
2. `rectified_flow_drop`: Conditional expectation projection identity on a finite coupling:
   `∑ w_i ‖v_i‖^2 = ‖v̄‖^2 + ∑ w_i ‖v_i - v̄‖^2`, proving rectified flow strictly reduces
   transport kinetic energy whenever conditional velocity variance is nonzero.
3. `euler_straight_exact`: Comparing `N`-step Euler integration `∑ (1 / N) • v_k` against
   1-step Euler `v_0` incurs exact error `‖(∑ (1 / N) • v_k) - v_0‖ ≤ (1 / N) * ∑ ‖v_k - v_0‖`,
   vanishing identically (`= 0`) for straight constant-velocity flows (`v_k = v_0`).
4. `ot_monotone_coupling`: On `ℝ`, for `x₀ < x₁` and `y₀ < y₁`, non-crossing monotone coupling
   strictly beats crossing coupling by exact quadratic penalty `2 (x₁ - x₀) (y₁ - y₀) > 0`.
5. `cfm_fm_obj_equiv`: Conditional vs. marginal flow-matching loss equivalence: for ANY field `u`
   and conditional target velocities `v_i` with weights `w_i` (`∑ w_i = 1`, `v̄ = ∑ w_i • v_i`),
   `∑ w_i ‖u - v_i‖^2 = ‖u - v̄‖^2 + ∑ w_i ‖v_i - v̄‖^2`, proving identical global minimizer `u* = v̄`.
-/

namespace Formal.Physics.FlowMatching

open scoped BigOperators

/-- **Theorem 1 (Discrete Benamou–Brenier Kinetic Action Floor & Straightness Identity).**
For `N ≥ 1` velocity steps `v : Fin N → E` in a real inner product space with net displacement
`D = ∑ k, v k` and mean step `vbar = ((N : ℝ)⁻¹) • D`:
`(N : ℝ) * ∑ k, ‖v k‖^2 = ‖D‖^2 + (N : ℝ) * ∑ k, ‖v k - vbar‖^2`,
hence `‖D‖^2 ≤ (N : ℝ) * ∑ k, ‖v k‖^2`. -/
theorem benamou_brenier_action {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

/-- **Theorem 2 (Rectified Flow Conditional-Projection Kinetic Energy Contraction).**
For weights `w : Fin M → ℝ` (`0 ≤ w i`, `∑ w i = 1`) and conditional displacements `v : Fin M → E`
with conditional mean `vbar = ∑ i, w i • v i`:
`∑ i, w i * ‖v i‖^2 = ‖vbar‖^2 + ∑ i, w i * ‖v i - vbar‖^2`,
hence `‖vbar‖^2 ≤ ∑ i, w i * ‖v i‖^2`. -/
theorem rectified_flow_drop {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

/-- **Theorem 3 (1-Step vs. `N`-Step Euler Integration Straightness Error Bound).**
For `N ≥ 1` velocity evaluations `v : Fin N → E` along an ODE path:
`‖((N : ℝ)⁻¹ • ∑ k, v k) - v₀‖ ≤ (N : ℝ)⁻¹ * ∑ k, ‖v k - v₀‖`,
which vanishes identically when `∀ k, v k = v₀` (exact 1-step generation for straight flows). -/
theorem euler_straight_exact {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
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

/-- **Theorem 4 (1D Optimal-Transport Non-Crossing Monotone Coupling Strict Optimality).**
For `x₀ < x₁` and `y₀ < y₁`, non-crossing coupling strictly beats crossing coupling by exact
positive penalty `2 * (x₁ - x₀) * (y₁ - y₀)`:
`((x₀ - y₁)^2 + (x₁ - y₀)^2) - ((x₀ - y₀)^2 + (x₁ - y₁)^2) = 2 * (x₁ - x₀) * (y₁ - y₀) > 0`. -/
theorem ot_monotone_coupling {x₀ x₁ y₀ y₁ : ℝ} (hx : x₀ < x₁) (hy : y₀ < y₁) :
    ((x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2) - ((x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2) =
      2 * (x₁ - x₀) * (y₁ - y₀) ∧
    (x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2 < (x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2 := by
  have hid : ((x₀ - y₁) ^ 2 + (x₁ - y₀) ^ 2) - ((x₀ - y₀) ^ 2 + (x₁ - y₁) ^ 2) =
      2 * (x₁ - x₀) * (y₁ - y₀) := by ring
  have hpos : 0 < 2 * (x₁ - x₀) * (y₁ - y₀) := by nlinarith
  exact ⟨hid, by linarith⟩

/-- **Theorem 5 (Exact Conditional vs. Marginal Flow-Matching Objective Equivalence).**
For any learned vector field `u : E` and conditional target velocities `v : Fin M → E` with
weights `w : Fin M → ℝ` (`0 ≤ w i`, `∑ w i = 1`, `vbar = ∑ i, w i • v i`):
`∑ i, w i * ‖u - v i‖^2 = ‖u - vbar‖^2 + ∑ i, w i * ‖v i - vbar‖^2`,
proving identical global minimizer `u* = vbar` with a `u`-independent constant offset. -/
theorem cfm_fm_obj_equiv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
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

end Formal.Physics.FlowMatching
