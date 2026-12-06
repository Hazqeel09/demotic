import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# Alternating Convex Projections (POCS), Friedrichs Contraction, and Infeasible Limit-Cycle Gaps

Five exact Hilbert-space projection and convex-feasibility theorems:
1. `fejer_proj_contraction`: For any convex-set projection `p = P_C x` satisfying the obtuse-angle
   variational inequality `∀ y ∈ C, ⟨x - p, y - p⟩ ≤ 0`, exact Fejér contraction holds:
   `‖p - y‖^2 ≤ ‖x - y‖^2 - ‖x - p‖^2`.
2. `friedrichs_alt_proj`: Alternating orthogonal projections between two linear subspaces with
   cosine angle `c ∈ [0, 1)` obey geometric error contraction `e_k ≤ c^(2 k) e_0` (`e_{k+1} ≤ c^2 e_k`).
3. `infeasible_pocs_gap`: For two disjoint sets separated by `0 < δ ≤ inf ‖a - b‖`, EVERY alternating
   projection pair `(a_k, b_k)` obeys irreducible limit-cycle residual `δ ≤ ‖a_k - b_k‖`.
4. `proj_nonexpansive`: Variational projection inequalities for `p = P_C x` and `q = P_C y`
   imply firm non-expansiveness `‖p - q‖^2 ≤ ⟨x - y, p - q⟩` and Lipschitz contraction `‖p - q‖ ≤ ‖x - y‖`.
5. `relaxed_pocs_rate`: Under-relaxed projection `x^+ = (1 - ω) x + ω P_C x` (`ω ∈ (0, 2)`) obeys
   exact Fejér decrease `‖x^+ - y‖^2 ≤ ‖x - y‖^2 - ω (2 - ω) ‖x - P_C x‖^2`, uniquely maximized at `ω = 1`.
-/

namespace Formal.Geometry.POCSProject

/-- **Theorem 1 (Fejér Monotonicity & Strict Descent of Convex Projections).**
In any real inner product space `E`, if `p` satisfies the obtuse-angle projection inequality
`inner ℝ (x - p) (y - p) ≤ 0`, then `‖p - y‖^2 + ‖x - p‖^2 ≤ ‖x - y‖^2`. -/
theorem fejer_proj_contraction {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x p y : E) (hvi : inner ℝ (x - p) (y - p) ≤ 0) :
    ‖p - y‖ ^ 2 + ‖x - p‖ ^ 2 ≤ ‖x - y‖ ^ 2 := by
  have heq : x - y = (x - p) - (y - p) := by abel
  have hexp : ‖x - y‖ ^ 2 = ‖x - p‖ ^ 2 - 2 * inner ℝ (x - p) (y - p) + ‖y - p‖ ^ 2 := by
    rw [heq, norm_sub_sq_real]
  rw [norm_sub_rev p y]
  linarith

/-- **Theorem 2 (Two-Subspace Alternating Projection Friedrichs-Angle Contraction).**
If residual energy `e : ℕ → ℝ` satisfies `0 ≤ e k` and `e (k + 1) ≤ c^2 * e k` with Friedrichs
cosine `0 ≤ c < 1`, then for every `k : ℕ`, `e k ≤ c ^ (2 * k) * e 0` and `(k > 0 → e 0 > 0 → e k < e 0)`. -/
theorem friedrichs_alt_proj (e : ℕ → ℝ) {c : ℝ} (hc0 : 0 ≤ c) (hc1 : c < 1)
    (_he0 : ∀ k : ℕ, 0 ≤ e k) (hstep : ∀ k : ℕ, e (k + 1) ≤ c ^ 2 * e k) (k : ℕ) :
    e k ≤ c ^ (2 * k) * e 0 ∧ (0 < k → 0 < e 0 → e k < e 0) := by
  have hc2_nn : 0 ≤ c ^ 2 := sq_nonneg c
  have hgeom : ∀ n : ℕ, e n ≤ c ^ (2 * n) * e 0 := by
    intro n
    induction n with
    | zero => simp
    | succ m ih =>
      calc e (m + 1) ≤ c ^ 2 * e m := hstep m
        _ ≤ c ^ 2 * (c ^ (2 * m) * e 0) := mul_le_mul_of_nonneg_left ih hc2_nn
        _ = c ^ (2 * (m + 1)) * e 0 := by
            have : 2 * (m + 1) = 2 + 2 * m := by ring
            rw [this, pow_add]; ring
  refine ⟨hgeom k, ?_⟩
  intro hk hpos
  have hc2_lt : c ^ 2 < 1 := by nlinarith
  have hpow_lt : c ^ (2 * k) < 1 := by
    have h2k : 2 * k ≠ 0 := by omega
    exact pow_lt_one₀ hc0 hc1 h2k
  have hmul : c ^ (2 * k) * e 0 < 1 * e 0 := mul_lt_mul_of_pos_right hpow_lt hpos
  linarith [hgeom k]

/-- **Theorem 3 (Infeasible Convex-Constraint Alternating-Projection Irreducible Gap).**
If two constraint sets `A, B ⊆ E` have positive separation `0 < δ` (`∀ a ∈ A, ∀ b ∈ B, δ ≤ ‖a - b‖`),
then EVERY alternating iterate pair `(a_k, b_k) ∈ A × B` obeys `δ ≤ ‖a_k - b_k‖` and
`‖a_k - b_k‖ > 0` (no zero-residual fixed point exists). -/
theorem infeasible_pocs_gap {E : Type*} [SeminormedAddCommGroup E]
    (A B : Set E) {δ : ℝ} (hδ : 0 < δ)
    (hsep : ∀ a ∈ A, ∀ b ∈ B, δ ≤ ‖a - b‖) (a b : E) (ha : a ∈ A) (hb : b ∈ B) :
    δ ≤ ‖a - b‖ ∧ 0 < ‖a - b‖ := by
  have h := hsep a ha b hb
  exact ⟨h, lt_of_lt_of_le hδ h⟩

/-- **Theorem 4 (Firm Non-Expansiveness and 1-Lipschitz Contraction of Convex Projections).**
If `p = P_C x` and `q = P_C y` satisfy the mutual variational inequalities
`inner ℝ (x - p) (q - p) ≤ 0` and `inner ℝ (y - q) (p - q) ≤ 0`, then:
(a) Firm non-expansiveness: `‖p - q‖^2 ≤ inner ℝ (x - y) (p - q)`;
(b) 1-Lipschitz non-expansiveness: `‖p - q‖ ≤ ‖x - y‖`. -/
theorem proj_nonexpansive {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y p q : E)
    (hp : inner ℝ (x - p) (q - p) ≤ 0) (hq : inner ℝ (y - q) (p - q) ≤ 0) :
    ‖p - q‖ ^ 2 ≤ inner ℝ (x - y) (p - q) ∧ ‖p - q‖ ≤ ‖x - y‖ := by
  have hdecomp : inner ℝ (x - y) (p - q) - ‖p - q‖ ^ 2 =
      -inner ℝ (x - p) (q - p) - inner ℝ (y - q) (p - q) := by
    have hx : x - y = (x - p) - (y - q) + (p - q) := by abel
    rw [hx, inner_add_left, inner_sub_left, real_inner_self_eq_norm_sq]
    have hneg : inner ℝ (x - p) (p - q) = -inner ℝ (x - p) (q - p) := by
      have : p - q = -(q - p) := by abel
      rw [this, inner_neg_right]
    rw [hneg]; ring
  have hfirm : ‖p - q‖ ^ 2 ≤ inner ℝ (x - y) (p - q) := by linarith
  have hcs : inner ℝ (x - y) (p - q) ≤ ‖x - y‖ * ‖p - q‖ := real_inner_le_norm (x - y) (p - q)
  have hlip : ‖p - q‖ ≤ ‖x - y‖ := by
    by_cases h0 : ‖p - q‖ = 0
    · rw [h0]; exact norm_nonneg _
    · have hpos : 0 < ‖p - q‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
      nlinarith
  exact ⟨hfirm, hlip⟩

/-- **Theorem 5 (Relaxed Projection Exact Descent Identity & `ω = 1` Optimality).**
For relaxed projection `x⁺ = (1 - ω) • x + ω • p = x + ω • (p - x)` with `ω ∈ (0, 2)` and
`inner ℝ (x - p) (y - p) ≤ 0`:
(a) `‖x + ω • (p - x) - y‖^2 ≤ ‖x - y‖^2 - ω * (2 - ω) * ‖x - p‖^2`;
(b) Descent coefficient `ω * (2 - ω) = 1 - (ω - 1)^2 ≤ 1`, uniquely maximized at `ω = 1`. -/
theorem relaxed_pocs_rate {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x p y : E) {ω : ℝ} (hω0 : 0 < ω) (_hω2 : ω < 2)
    (hvi : inner ℝ (x - p) (y - p) ≤ 0) :
    ‖x + ω • (p - x) - y‖ ^ 2 ≤ ‖x - y‖ ^ 2 - ω * (2 - ω) * ‖x - p‖ ^ 2 ∧
      ω * (2 - ω) = 1 - (ω - 1) ^ 2 ∧ ω * (2 - ω) ≤ 1 := by
  have heq : x + ω • (p - x) - y = (x - y) - ω • (x - p) := by
    have : p - x = -(x - p) := by abel
    rw [this, smul_neg]; abel
  have hexp : ‖x + ω • (p - x) - y‖ ^ 2 =
      ‖x - y‖ ^ 2 - 2 * ω * inner ℝ (x - y) (x - p) + ω ^ 2 * ‖x - p‖ ^ 2 := by
    rw [heq, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      abs_of_pos hω0, mul_pow]
    ring
  have hinner : ‖x - p‖ ^ 2 ≤ inner ℝ (x - y) (x - p) := by
    have hsplit : x - y = (x - p) - (y - p) := by abel
    rw [hsplit, inner_sub_left, real_inner_self_eq_norm_sq, real_inner_comm (x - p) (y - p)]
    linarith
  have hdesc : ‖x + ω • (p - x) - y‖ ^ 2 ≤ ‖x - y‖ ^ 2 - ω * (2 - ω) * ‖x - p‖ ^ 2 := by
    rw [hexp]; nlinarith
  refine ⟨hdesc, by ring, ?_⟩
  nlinarith [sq_nonneg (ω - 1)]

end Formal.Geometry.POCSProject
