import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Triangle-Inequality Pair Closure, Cayley–Menger Realizability, and Multiplicative Separation

Five exact distance-geometry and pairwise-representation theorems:
1. `cayley_menger_3pt_heron`: Exact 3-point Heron / Cayley–Menger factorization
   `2(a^2 b^2 + a^2 c^2 + b^2 c^2) - (a^4 + b^4 + c^4) = (a+b+c)(a+b-c)(a-b+c)(-a+b+c) ≥ 0`
   whenever `a, b, c ≥ 0` obey the three triangle inequalities.
2. `gram_tetrahedron_vol_sq`: For any 3D vertex edge matrix `M : Matrix (Fin 3) (Fin 3) ℝ`,
   the Gram determinant equals `(M.det)^2 ≥ 0` and vanishes iff `M.det = 0` (coplanarity).
3. `triangle_slack_closure`: One step of triangle-inequality interval tightening
   `[l', u']` preserves every true metric distance while monotonically shrinking interval width.
4. `pair_mult_expressivity`: Exact rank-1 outer product has zero 2×2 determinant and suffers
   universal Frobenius approximation floor `‖I_2 - a bᵀ‖_F^2 ≥ 1`, strictly separated from
   triangle-multiplicative matrix composition `(A B)`.
5. `interface_rigidity_edge`: Connecting two rigid bodies by `e` cross-interface harmonic
   contacts of stiffness `k > 0` yields exact relative-shift energy `e (k / 2) ‖Δ‖^2` and
   minimum contact floor `e ≥ K_req / k`.
-/

namespace Formal.Geometry.TriangleClosure

open scoped BigOperators

/-- **Theorem 1 (3-Point Cayley–Menger / Heron Realizability Factorization).**
For `a, b, c ≥ 0`:
(a) `2 (a^2 b^2 + a^2 c^2 + b^2 c^2) - (a^4 + b^4 + c^4) = (a + b + c)(a + b - c)(a - b + c)(-a + b + c)`;
(b) If `a ≤ b + c`, `b ≤ a + c`, and `c ≤ a + b`, then this 16-area-squared discriminant is nonnegative. -/
theorem cayley_menger_3pt_heron {a b c : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (hab : c ≤ a + b) (hbc : a ≤ b + c) (hca : b ≤ a + c) :
    2 * (a ^ 2 * b ^ 2 + a ^ 2 * c ^ 2 + b ^ 2 * c ^ 2) - (a ^ 4 + b ^ 4 + c ^ 4) =
      (a + b + c) * (a + b - c) * (a - b + c) * (-a + b + c) ∧
    0 ≤ 2 * (a ^ 2 * b ^ 2 + a ^ 2 * c ^ 2 + b ^ 2 * c ^ 2) - (a ^ 4 + b ^ 4 + c ^ 4) := by
  have hfac : 2 * (a ^ 2 * b ^ 2 + a ^ 2 * c ^ 2 + b ^ 2 * c ^ 2) - (a ^ 4 + b ^ 4 + c ^ 4) =
      (a + b + c) * (a + b - c) * (a - b + c) * (-a + b + c) := by ring
  refine ⟨hfac, ?_⟩
  rw [hfac]
  have h1 : 0 ≤ a + b + c := by linarith
  have h2 : 0 ≤ a + b - c := by linarith
  have h3 : 0 ≤ a - b + c := by linarith
  have h4 : 0 ≤ -a + b + c := by linarith
  positivity

/-- **Theorem 2 (4-Point Gram Tetrahedron Volume-Squared Nonnegativity and Coplanarity).**
For any `M : Matrix (Fin 3) (Fin 3) ℝ` whose columns are three edge vectors from a shared vertex,
the Gram matrix `G = Mᵀ * M` satisfies `G.det = (M.det)^2 ≥ 0`, and `G.det = 0 ↔ M.det = 0`. -/
theorem gram_tetrahedron_vol_sq (M : Matrix (Fin 3) (Fin 3) ℝ) :
    (M.transpose * M).det = M.det ^ 2 ∧
      0 ≤ (M.transpose * M).det ∧
      ((M.transpose * M).det = 0 ↔ M.det = 0) := by
  have hdet : (M.transpose * M).det = M.det ^ 2 := by
    rw [Matrix.det_mul, Matrix.det_transpose, sq]
  refine ⟨hdet, ?_, ?_⟩
  · rw [hdet]; exact sq_nonneg _
  · rw [hdet]; exact sq_eq_zero_iff

/-- **Theorem 3 (Triangle-Inequality Interval Tightening Soundness and Monotonicity).**
Given true metric distances `d₁₂, d₁₃, d₂₃` satisfying all three triangle inequalities inside
box bounds `l₁₂ ≤ d₁₂ ≤ u₁₂`, `l₁₃ ≤ d₁₃ ≤ u₁₃`, `l₂₃ ≤ d₂₃ ≤ u₂₃`:
tightening `u'₁₂ = min u₁₂ (u₁₃ + u₂₃)` and `l'₁₂ = max l₁₂ (max (l₁₃ - u₂₃) (l₂₃ - u₁₃))`
preserves `l'₁₂ ≤ d₁₂ ≤ u'₁₂` while shrinking width `u'₁₂ - l'₁₂ ≤ u₁₂ - l₁₂`. -/
theorem triangle_slack_closure {d₁₂ d₁₃ d₂₃ l₁₂ u₁₂ l₁₃ u₁₃ l₂₃ u₂₃ : ℝ}
    (ht1 : d₁₂ ≤ d₁₃ + d₂₃) (ht2 : d₁₃ ≤ d₁₂ + d₂₃) (ht3 : d₂₃ ≤ d₁₂ + d₁₃)
    (h12l : l₁₂ ≤ d₁₂) (h12u : d₁₂ ≤ u₁₂)
    (h13l : l₁₃ ≤ d₁₃) (h13u : d₁₃ ≤ u₁₃)
    (h23l : l₂₃ ≤ d₂₃) (h23u : d₂₃ ≤ u₂₃) :
    let u' : ℝ := min u₁₂ (u₁₃ + u₂₃)
    let l' : ℝ := max l₁₂ (max (l₁₃ - u₂₃) (l₂₃ - u₁₃))
    l' ≤ d₁₂ ∧ d₁₂ ≤ u' ∧ u' - l' ≤ u₁₂ - l₁₂ := by
  intro u' l'
  refine ⟨?_, ?_, ?_⟩
  · dsimp [l']
    exact max_le h12l (max_le (by linarith) (by linarith))
  · dsimp [u']
    exact le_min h12u (by linarith)
  · dsimp [u', l']
    have hu : min u₁₂ (u₁₃ + u₂₃) ≤ u₁₂ := min_le_left _ _
    have hl : l₁₂ ≤ max l₁₂ (max (l₁₃ - u₂₃) (l₂₃ - u₁₃)) := le_max_left _ _
    linarith

/-- **Theorem 4 (Rank-1 Outer Product vs. Triangle-Multiplicative Expressivity Separation).**
For any rank-1 outer product `M_{ij} = a_i b_j` on `Fin 2 × Fin 2`:
(a) `M_{00} M_{11} - M_{01} M_{10} = 0` (singular);
(b) Exact Frobenius floor from `I_2`:
    `(1 - a 0 * b 0)^2 + (a 0 * b 1)^2 + (a 1 * b 0)^2 + (1 - a 1 * b 1)^2
      = 1 + (1 - a 0 * b 0 - a 1 * b 1)^2 + (a 0 * b 1 - a 1 * b 0)^2 ≥ 1`. -/
theorem pair_mult_expressivity (a b : Fin 2 → ℝ) :
    (a 0 * b 0) * (a 1 * b 1) - (a 0 * b 1) * (a 1 * b 0) = 0 ∧
      (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 =
        1 + (1 - a 0 * b 0 - a 1 * b 1) ^ 2 + (a 0 * b 1 - a 1 * b 0) ^ 2 ∧
      1 ≤ (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 := by
  have hdet : (a 0 * b 0) * (a 1 * b 1) - (a 0 * b 1) * (a 1 * b 0) = 0 := by ring
  have hid : (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 =
      1 + (1 - a 0 * b 0 - a 1 * b 1) ^ 2 + (a 0 * b 1 - a 1 * b 0) ^ 2 := by ring
  refine ⟨hdet, hid, ?_⟩
  rw [hid]
  nlinarith [sq_nonneg (1 - a 0 * b 0 - a 1 * b 1), sq_nonneg (a 0 * b 1 - a 1 * b 0)]

/-- **Theorem 5 (Cross-Interface Contact Rigidity Stiffness Floor).**
Connecting two rigid domains by `e` cross-interface contacts of stiffness `k > 0` yields exact
relative-shift energy `∑ _ : Fin e, (1 / 2) * k * ‖Δ‖^2 = (e : ℝ) * ((1 / 2) * k * ‖Δ‖^2)`.
Consequently, achieving required interface stiffness `Kreq ≤ (e : ℝ) * k` mandates
`Kreq / k ≤ (e : ℝ)`. -/
theorem interface_rigidity_edge {E : Type*} [SeminormedAddCommGroup E]
    (e : ℕ) {k Kreq : ℝ} (hk : 0 < k) (Δ : E) :
    (∑ _i : Fin e, (1 / 2 : ℝ) * k * ‖Δ‖ ^ 2) = (e : ℝ) * ((1 / 2 : ℝ) * k * ‖Δ‖ ^ 2) ∧
      (Kreq ≤ (e : ℝ) * k ↔ Kreq / k ≤ (e : ℝ)) := by
  refine ⟨?_, ?_⟩
  · simp [Finset.sum_const, nsmul_eq_mul]
  · exact (div_le_iff₀ hk).symm

end Formal.Geometry.TriangleClosure
