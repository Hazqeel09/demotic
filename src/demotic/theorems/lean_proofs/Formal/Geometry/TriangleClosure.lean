import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Triangle-Inequality Pair Closure, Heron/Cayley–Menger Identities, and Elementary Pair Facts

Seven distance-geometry and elementary pair-fact theorems:
1. `cayley_menger_3pt_heron`: Exact 3-point Heron / Cayley–Menger factorization
   `2(a^2 b^2 + a^2 c^2 + b^2 c^2) - (a^4 + b^4 + c^4) = (a+b+c)(a+b-c)(a-b+c)(-a+b+c) ≥ 0`
   whenever `a, b, c ≥ 0` obey the three triangle inequalities.
2. `gram_tetrahedron_vol_sq`: For any 3D vertex edge matrix `M : Matrix (Fin 3) (Fin 3) ℝ`,
   the Gram determinant equals `(M.det)^2 ≥ 0` and vanishes iff `M.det = 0` (coplanarity).
3. `triangle_slack_closure`: One step of triangle-inequality interval tightening
   `[l', u']` preserves every true metric distance while monotonically shrinking interval width.
4. `rank_one_frobenius_from_identity`: `2×2` rank-one matrices `a bᵀ` satisfy
   `‖I_2 - a bᵀ‖_F^2 = 1 + (…)^2 + (…)^2 ≥ 1` with equality iff `a·b = 1 ∧ a₀b₁ = a₁b₀`;
   plus `planar_points_heron` and `cayley_menger_det_three_points` (Cayley–Menger / Heron).
5. `interface_rigidity_edge`: Connecting two rigid bodies by `e` cross-interface harmonic
   contacts of stiffness `k > 0` yields exact relative-shift energy `e (k / 2) ‖Δ‖^2` and
   minimum contact floor `e ≥ K_req / k`.
-/

namespace Formal.Geometry.TriangleClosure

open scoped BigOperators

/-- **Theorem 1 (3-Point Cayley–Menger / Heron Factorization).**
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

/-- **Theorem 4 (Frobenius distance from `I₂` to the rank-one matrices `a bᵀ`, `2 × 2`).**
For `a b : Fin 2 → ℝ`, with `Q = (1 - a₀b₀)² + (a₀b₁)² + (a₁b₀)² + (1 - a₁b₁)²`
(`= ‖I₂ - a bᵀ‖_F²`):
(a) `det (a bᵀ) = 0`;
(b) `Q = 1 + (1 - a₀b₀ - a₁b₁)² + (a₀b₁ - a₁b₀)²`, hence `1 ≤ Q`;
(c) `Q = 1 ↔ (a₀b₀ + a₁b₁ = 1 ∧ a₀b₁ = a₁b₀)`;
(d) the witness `a = b = e₁ = (1, 0)` attains `Q = 1`.
So `1 = min_{rank ≤ 1} ‖I₂ - ·‖_F²` (the `2×2` case of Eckart–Young–Mirsky with `σ₂(I₂)² = 1`). -/
theorem rank_one_frobenius_from_identity (a b : Fin 2 → ℝ) :
    (a 0 * b 0) * (a 1 * b 1) - (a 0 * b 1) * (a 1 * b 0) = 0 ∧
      (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 =
        1 + (1 - a 0 * b 0 - a 1 * b 1) ^ 2 + (a 0 * b 1 - a 1 * b 0) ^ 2 ∧
      1 ≤ (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 ∧
      ((1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 = 1 ↔
        (a 0 * b 0 + a 1 * b 1 = 1 ∧ a 0 * b 1 = a 1 * b 0)) ∧
      (let e : Fin 2 → ℝ := ![1, 0]
       (1 - e 0 * e 0) ^ 2 + (e 0 * e 1) ^ 2 + (e 1 * e 0) ^ 2 + (1 - e 1 * e 1) ^ 2 = 1) := by
  have hid : (1 - a 0 * b 0) ^ 2 + (a 0 * b 1) ^ 2 + (a 1 * b 0) ^ 2 + (1 - a 1 * b 1) ^ 2 =
      1 + (1 - a 0 * b 0 - a 1 * b 1) ^ 2 + (a 0 * b 1 - a 1 * b 0) ^ 2 := by ring
  refine ⟨by ring, hid, ?_, ?_, ?_⟩
  · rw [hid]; nlinarith [sq_nonneg (1 - a 0 * b 0 - a 1 * b 1), sq_nonneg (a 0 * b 1 - a 1 * b 0)]
  · rw [hid]
    constructor
    · intro h
      have h1 : (1 - a 0 * b 0 - a 1 * b 1) ^ 2 = 0 := by
        nlinarith [sq_nonneg (1 - a 0 * b 0 - a 1 * b 1), sq_nonneg (a 0 * b 1 - a 1 * b 0)]
      have h2 : (a 0 * b 1 - a 1 * b 0) ^ 2 = 0 := by
        nlinarith [sq_nonneg (1 - a 0 * b 0 - a 1 * b 1), sq_nonneg (a 0 * b 1 - a 1 * b 0)]
      have h1' := pow_eq_zero_iff (two_ne_zero) |>.mp h1
      have h2' := pow_eq_zero_iff (two_ne_zero) |>.mp h2
      constructor <;> linarith
    · rintro ⟨h1, h2⟩
      have : 1 - a 0 * b 0 - a 1 * b 1 = 0 := by linarith
      have h3 : a 0 * b 1 - a 1 * b 0 = 0 := by linarith
      rw [this, h3]; norm_num
  · intro e; simp [e]

/-- **Theorem 4b (Planar realizability, necessary direction of the triangle condition).**
For any three points `p q r` of `ℝ²` with squared side lengths
`A = |q - r|²`, `B = |p - r|²`, `C = |p - q|²`:
`2 (A B + A C + B C) - (A² + B² + C²) = 4 · cross²`, where
`cross = (q₁ - p₁)(r₂ - p₂) - (q₂ - p₂)(r₁ - p₁)` (twice the signed area); in particular it is `≥ 0`.
(That nonnegativity plus the triangle inequalities is also sufficient for realizability in `ℝ²`
is classical, Blumenthal 1953, and is *not* formalized here.) -/
theorem planar_points_heron (p₁ p₂ q₁ q₂ r₁ r₂ : ℝ) :
    let A : ℝ := (q₁ - r₁) ^ 2 + (q₂ - r₂) ^ 2
    let B : ℝ := (p₁ - r₁) ^ 2 + (p₂ - r₂) ^ 2
    let C : ℝ := (p₁ - q₁) ^ 2 + (p₂ - q₂) ^ 2
    2 * (A * B + A * C + B * C) - (A ^ 2 + B ^ 2 + C ^ 2) =
        4 * ((q₁ - p₁) * (r₂ - p₂) - (q₂ - p₂) * (r₁ - p₁)) ^ 2 ∧
      0 ≤ 2 * (A * B + A * C + B * C) - (A ^ 2 + B ^ 2 + C ^ 2) := by
  intro A B C
  have h : 2 * (A * B + A * C + B * C) - (A ^ 2 + B ^ 2 + C ^ 2) =
      4 * ((q₁ - p₁) * (r₂ - p₂) - (q₂ - p₂) * (r₁ - p₁)) ^ 2 := by
    simp only [A, B, C]; ring
  exact ⟨h, by rw [h]; positivity⟩

/-- **Theorem 4c (Cayley–Menger determinant for three points).**
For squared edge lengths `x y z` (`x = a²`, `y = b²`, `z = c²`), the bordered determinant
`det [[0,1,1,1],[1,0,z,y],[1,z,0,x],[1,y,x,0]] = -(2 (x y + x z + y z) - (x² + y² + z²))`,
i.e. `-16 Area²` (Blumenthal 1953, Ch. IV; Heron). -/
theorem cayley_menger_det_three_points (x y z : ℝ) :
    (!![0, 1, 1, 1; 1, 0, z, y; 1, z, 0, x; 1, y, x, 0] : Matrix (Fin 4) (Fin 4) ℝ).det =
      -(2 * (x * y + x * z + y * z) - (x ^ 2 + y ^ 2 + z ^ 2)) := by
  simp [Matrix.det_succ_row_zero, Fin.sum_univ_succ, Fin.succAbove]
  ring

/-- **Theorem 5 (Parallel harmonic contacts: energy and contact-count floor; elementary).**
Modelling assumption: each contact is an independent harmonic spring of stiffness `k` with the same
shift `Δ` (energy `(1/2) k ‖Δ‖²` by definition), and stiffnesses add in parallel.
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
