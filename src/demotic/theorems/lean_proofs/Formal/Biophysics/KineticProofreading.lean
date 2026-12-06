import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Exact Kinetic Proofreading Error-Affinity and Multi-Stage Yield–Error Barriers

Machine-checked Lean 4 / Mathlib formalization of:
1. Closed-form steady-state rate balance of the reversible 1-stage Hopfield–Ninio kinetic
   proofreading network (`kpr1_steady_state`) and exact detailed-balance rigidity
   (`kpr1_equilibrium_identity`).
2. Strict monotonicity of proofreading error in catalytic speed (`kpr1_speed_monotone`).
3. The exact finite-affinity & finite-speed 1-stage error floor
   `η ≥ γ⁻¹ ((√a + √γ) / (1 + √(a γ)))²` (strict whenever `a > 1` or `w > 0`)
   (`kpr1_exact_error_floor`), its exact sharpness as `x → 0⁺` at `y = √(a / γ)`
   (`kpr1_floor_sharp`), and exact inverse minimum cycle affinity
   `F > 2 ln((√γ - √(γ η)) / (γ √η - 1))` (`kpr1_min_affinity`).
4. The exact `M`-checkpoint yield–error Pareto frontier
   `∏_j (γ - (γ - 1) f_j)⁻¹ ≥ (γ - (γ - 1) Y^(1/M))⁻ᴹ` with strict equal-allocation optimality
   (`kpr_cascade_pareto_frontier`) and exact yield / futile-cycling waste bounds
   (`kpr_yield_waste_bounds`).
5. The universal, number-of-stages-independent yield–error inequality
   `η ≥ Y^(γ - 1)` (`kpr_universal_yield_error_law`) and its asymptotic attainment as
   `M → ∞` (`kpr_pareto_tendsto_universal`).
6. The per-stage cascade factor `(γ - (γ - 1) f)⁻¹` from the splitting probabilities
   `kf/(kf+kd)`, `kf/(kf+γ kd)` (`stage_error_ratio`, `cascade_error_derivation`); these
   probabilities are definitions, see Part 3 for the modelling assumptions.

Scope: Part 1 verifies rate balance of the two intermediates at fixed substrate concentration; it
does not formalize a full Markov-chain steady-state theorem. The Hopfield limit `1/γ²` and the
detailed-balance value `1/γ` are classical (Hopfield 1974; Ninio 1975).
-/

open scoped BigOperators

namespace Solved.Biophysics.KPR

/-! ### Part 1: Reversible 1-Stage Hopfield–Ninio Network -/

/-- Exact steady-state concentration `C₀` of the initial bound complex in the reversible
1-stage Hopfield–Ninio proofreading network. -/
noncomputable def kpr1C0 (S k_on k_off m_p m_m d_p d_m v : ℝ) : ℝ :=
  S * (k_on * (m_m + d_p + v) + d_m * m_m) / (k_off * (m_m + d_p + v) + m_p * (d_p + v))

/-- Exact steady-state concentration `C₁` of the proofread intermediate. -/
noncomputable def kpr1C1 (S k_on k_off m_p m_m d_p d_m v : ℝ) : ℝ :=
  S * (k_on * m_p + d_m * (k_off + m_p)) / (k_off * (m_m + d_p + v) + m_p * (d_p + v))

/-- Dimensionless 1-stage Hopfield–Ninio error ratio `η(γ, a; x, y, w) = [C₁,W] / [C₁,R]` where
`γ > 1` is the wrong/right off-rate ratio, `a = exp(F)` is the cycle affinity factor,
`x = m_p / k_off`, `y = d_p / m_m`, and `w = v / m_m`. -/
noncomputable def kpr1Error (γ a x y w : ℝ) : ℝ :=
  ((a + y * (γ + x)) / (a + y * (1 + x)))
    * (((1 + x) * (y + w) + 1) / ((γ + x) * (γ * y + w) + γ))

/-- Exact finite-affinity 1-stage error floor `γ⁻¹ ((√a + √γ) / (1 + √(a γ)))²`. -/
noncomputable def kpr1Floor (γ a : ℝ) : ℝ :=
  (1 / γ) * ((Real.sqrt a + Real.sqrt γ) / (1 + Real.sqrt (a * γ))) ^ 2

/-- **Theorem 1 (Closed-form steady-state rate-balance & dimensionless error reduction)**:
For any positive rate constants `(k_on, k_off, m_p, m_m, d_p, d_m)` and `v ≥ 0`, `(kpr1C0, kpr1C1)`
satisfies the exact steady-state chemical master equations at both `C₀` and `C₁`. When non-cognate
unbinding and discard rates scale by `γ > 0` (`k_off_W = γ k_off`, `d_p_W = γ d_p`), the
steady-state product error ratio `[C₁,W] / [C₁,R]` equals `kpr1Error γ a x y w`. -/
theorem kpr1_steady_state {S k_on k_off m_p m_m d_p d_m v γ : ℝ}
    (hS : 0 < S) (hkon : 0 < k_on) (hkoff : 0 < k_off)
    (hmp : 0 < m_p) (hmm : 0 < m_m) (hdp : 0 < d_p) (hdm : 0 < d_m)
    (hv : 0 ≤ v) (hγ : 0 < γ) :
    let c0 := kpr1C0 S k_on k_off m_p m_m d_p d_m v
    let c1 := kpr1C1 S k_on k_off m_p m_m d_p d_m v
    let c1W := kpr1C1 S k_on (γ * k_off) m_p m_m (γ * d_p) d_m v
    ((k_off + m_p) * c0 - m_m * c1 = k_on * S)
      ∧ (-m_p * c0 + (m_m + d_p + v) * c1 = d_m * S)
      ∧ c1W / c1 = kpr1Error γ (k_on * m_p * d_p / (k_off * m_m * d_m))
          (m_p / k_off) (d_p / m_m) (v / m_m) := by
  intro c0 c1 c1W
  have hdet : 0 < k_off * (m_m + d_p + v) + m_p * (d_p + v) := by positivity
  have hdetW : 0 < (γ * k_off) * (m_m + γ * d_p + v) + m_p * (γ * d_p + v) := by positivity
  have hnumR : 0 < k_on * m_p + d_m * (k_off + m_p) := by positivity
  have hbal0 : (k_off + m_p) * c0 - m_m * c1 = k_on * S := by
    dsimp only [c0, c1]; unfold kpr1C0 kpr1C1
    field_simp [ne_of_gt hdet]; ring
  have hbal1 : -m_p * c0 + (m_m + d_p + v) * c1 = d_m * S := by
    dsimp only [c0, c1]; unfold kpr1C0 kpr1C1
    field_simp [ne_of_gt hdet]; ring
  have hratio : c1W / c1 = kpr1Error γ (k_on * m_p * d_p / (k_off * m_m * d_m))
      (m_p / k_off) (d_p / m_m) (v / m_m) := by
    dsimp only [c1W, c1]; unfold kpr1C1 kpr1Error
    have ha_den : 0 < k_on * m_p * d_p / (k_off * m_m * d_m) + d_p / m_m * (1 + m_p / k_off) := by
      positivity
    have hden2 : 0 < (γ + m_p / k_off) * (γ * (d_p / m_m) + v / m_m) + γ := by positivity
    field_simp [ne_of_gt hS, ne_of_gt hkoff, ne_of_gt hmm, ne_of_gt hdm,
      ne_of_gt hdet, ne_of_gt hdetW, ne_of_gt hnumR, ne_of_gt ha_den, ne_of_gt hden2]
    ring
  exact ⟨hbal0, hbal1, hratio⟩

/-- **Theorem 2 (Detailed-balance equilibrium rigidity)**:
Under detailed balance (`a = 1`, zero cycle affinity):
1. At zero catalytic speed (`w = 0`), `η(γ, 1; x, y, 0) = 1 / γ` identically for ALL `x, y > 0`.
2. At any positive catalytic speed (`w > 0`) with `γ > 1`, `η(γ, 1; x, y, w) > 1 / γ`. -/
theorem kpr1_equilibrium_identity {γ x y w : ℝ}
    (hγ : 1 < γ) (hx : 0 < x) (hy : 0 < y) :
    kpr1Error γ 1 x y 0 = 1 / γ
      ∧ (0 < w → 1 / γ < kpr1Error γ 1 x y w) := by
  have hγ0 : 0 < γ := by linarith
  have h1 : kpr1Error γ 1 x y 0 = 1 / γ := by
    unfold kpr1Error
    have hd1 : 0 < 1 + y * (1 + x) := by positivity
    have hd2 : 0 < (γ + x) * (γ * y + 0) + γ := by positivity
    field_simp [ne_of_gt hγ0, ne_of_gt hd1, ne_of_gt hd2]
    ring
  refine ⟨h1, fun hw => ?_⟩
  unfold kpr1Error
  have hd1 : 0 < 1 + y * (1 + x) := by positivity
  have hd2 : 0 < (γ + x) * (γ * y + w) + γ := by positivity
  rw [div_mul_div_comm, div_lt_div_iff₀ hγ0 (mul_pos hd1 hd2)]
  have hdiff :
      γ * ((1 + y * (γ + x)) * ((1 + x) * (y + w) + 1))
        - 1 * ((1 + y * (1 + x)) * ((γ + x) * (γ * y + w) + γ))
      = (γ - 1) * w * (x + (1 + x) * (γ + x) * y) := by ring
  have hpos : 0 < (γ - 1) * w * (x + (1 + x) * (γ + x) * y) := by
    have hγm1 : 0 < γ - 1 := by linarith
    positivity
  linarith

/-- **Theorem 3 (Speed–accuracy monotonicity)**:
For every `γ > 1`, `a > 0`, `x > 0`, `y > 0`, increasing the catalytic speed `w = v / m_m`
strictly increases the proofreading error: `0 ≤ w₁ < w₂ → η(γ, a; x, y, w₁) < η(γ, a; x, y, w₂)`. -/
theorem kpr1_speed_monotone {γ a x y w₁ w₂ : ℝ}
    (hγ : 1 < γ) (ha : 0 < a) (hx : 0 < x) (hy : 0 < y)
    (hw₁ : 0 ≤ w₁) (hw : w₁ < w₂) :
    kpr1Error γ a x y w₁ < kpr1Error γ a x y w₂ := by
  have hγ0 : 0 < γ := by linarith
  have hw₂ : 0 < w₂ := by linarith
  unfold kpr1Error
  have hpref : 0 < (a + y * (γ + x)) / (a + y * (1 + x)) := by positivity
  refine mul_lt_mul_of_pos_left ?_ hpref
  have hd1 : 0 < (γ + x) * (γ * y + w₁) + γ := by positivity
  have hd2 : 0 < (γ + x) * (γ * y + w₂) + γ := by positivity
  rw [div_lt_div_iff₀ hd1 hd2]
  have hdiff :
      ((1 + x) * (y + w₂) + 1) * ((γ + x) * (γ * y + w₁) + γ)
        - ((1 + x) * (y + w₁) + 1) * ((γ + x) * (γ * y + w₂) + γ)
      = (w₂ - w₁) * (γ - 1) * ((1 + x) * (γ + x) * y + x) := by ring
  have hpos : 0 < (w₂ - w₁) * (γ - 1) * ((1 + x) * (γ + x) * y + x) := by
    have hwdiff : 0 < w₂ - w₁ := by linarith
    have hγm1 : 0 < γ - 1 := by linarith
    positivity
  linarith

/-- **Theorem 4 (Exact finite-affinity & finite-speed 1-stage error floor)**:
For every `γ > 1`, cycle affinity factor `a ≥ 1`, and positive kinetic parameters `x, y > 0`, `w ≥ 0`:
1. `kpr1Floor γ a ≤ kpr1Error γ a x y w`,
2. Strict inequality `kpr1Floor γ a < kpr1Error γ a x y w` whenever `a > 1` or `w > 0`,
3. Whenever `a > 1`, `kpr1Floor γ a` strictly dominates BOTH the Hopfield limit `1 / γ²`
   AND the driving-limited bound `1 / (γ a)`. -/
theorem kpr1_exact_error_floor {γ a x y w : ℝ}
    (hγ : 1 < γ) (ha : 1 ≤ a) (hx : 0 < x) (hy : 0 < y) (hw : 0 ≤ w) :
    kpr1Floor γ a ≤ kpr1Error γ a x y w
      ∧ ((1 < a ∨ 0 < w) → kpr1Floor γ a < kpr1Error γ a x y w)
      ∧ (1 < a → 1 / γ ^ 2 < kpr1Floor γ a ∧ 1 / (γ * a) < kpr1Floor γ a) := by
  have hγ0 : 0 < γ := by linarith
  have ha0 : 0 < a := by linarith
  have hsγ_pos : 0 < Real.sqrt γ := Real.sqrt_pos.mpr hγ0
  have hsa_pos : 0 < Real.sqrt a := Real.sqrt_pos.mpr ha0
  have hsqγ : Real.sqrt γ ^ 2 = γ := Real.sq_sqrt (le_of_lt hγ0)
  have hsqa : Real.sqrt a ^ 2 = a := Real.sq_sqrt (le_of_lt ha0)
  have hprod_sr : Real.sqrt (a * γ) = Real.sqrt a * Real.sqrt γ :=
    Real.sqrt_mul (le_of_lt ha0) γ
  -- Step 1: reduce w ≥ 0 to w = 0
  have hle_w : kpr1Error γ a x y 0 ≤ kpr1Error γ a x y w := by
    rcases eq_or_lt_of_le hw with rfl | hwpos
    · exact le_rfl
    · exact le_of_lt (kpr1_speed_monotone hγ ha0 hx hy le_rfl hwpos)
  -- Step 2: rewrite η(w = 0) = γ⁻¹ * ((1 + A)(a + B)) / ((a + A)(1 + B)) with A = y(1+x), B = y(γ+x)
  let A : ℝ := y * (1 + x)
  let B : ℝ := y * (γ + x)
  have hA_pos : 0 < A := by positivity
  have hB_pos : 0 < B := by positivity
  have hB_lt : B < γ * A := by
    dsimp only [A, B]
    have hdiff : γ * (y * (1 + x)) - y * (γ + x) = y * x * (γ - 1) := by ring
    have hpos : 0 < y * x * (γ - 1) := by
      have hγm1 : 0 < γ - 1 := by linarith
      positivity
    linarith
  have hη0_eq : kpr1Error γ a x y 0 = (1 / γ) * ((1 + A) * (a + B) / ((a + A) * (1 + B))) := by
    unfold kpr1Error; dsimp only [A, B]
    have hd1 : 0 < a + y * (1 + x) := by positivity
    have hd2 : 0 < (γ + x) * (γ * y + 0) + γ := by positivity
    have hd3 : 0 < 1 + y * (γ + x) := by positivity
    field_simp [ne_of_gt hγ0, ne_of_gt hd1, ne_of_gt hd2, ne_of_gt hd3]
    ring
  -- Step 3: AM-GM bound on A: ((√a + √γ) / (1 + √(a γ)))² ≤ (1 + A)(a + γ A) / ((a + A)(1 + γ A))
  have hamgm : ((Real.sqrt a + Real.sqrt γ) / (1 + Real.sqrt (a * γ))) ^ 2
      ≤ (1 + A) * (a + γ * A) / ((a + A) * (1 + γ * A)) := by
    rw [div_pow, hprod_sr]
    have hd1 : 0 < (1 + Real.sqrt a * Real.sqrt γ) ^ 2 := by positivity
    have hd2 : 0 < (a + A) * (1 + γ * A) := by positivity
    rw [div_le_div_iff₀ hd1 hd2]
    have hident :
        (1 + A) * (a + γ * A) * (1 + Real.sqrt a * Real.sqrt γ) ^ 2
          - (Real.sqrt a + Real.sqrt γ) ^ 2 * ((a + A) * (1 + γ * A))
        = (a - 1) * (γ - 1) * (Real.sqrt a - Real.sqrt γ * A) ^ 2 := by
      have h1 : Real.sqrt a ^ 2 = a := hsqa
      have h2 : Real.sqrt γ ^ 2 = γ := hsqγ
      have hexp :
          (1 + A) * (Real.sqrt a ^ 2 + Real.sqrt γ ^ 2 * A) * (1 + Real.sqrt a * Real.sqrt γ) ^ 2
            - (Real.sqrt a + Real.sqrt γ) ^ 2 * ((Real.sqrt a ^ 2 + A) * (1 + Real.sqrt γ ^ 2 * A))
          = (Real.sqrt a ^ 2 - 1) * (Real.sqrt γ ^ 2 - 1) * (Real.sqrt a - Real.sqrt γ * A) ^ 2 := by
        ring
      rwa [h1, h2] at hexp
    have hnn : 0 ≤ (a - 1) * (γ - 1) * (Real.sqrt a - Real.sqrt γ * A) ^ 2 :=
      mul_nonneg (mul_nonneg (by linarith) (by linarith)) (sq_nonneg _)
    linarith
  -- Step 4: monotonicity in B < γ A
  have hB_mon : (1 + A) * (a + γ * A) / ((a + A) * (1 + γ * A))
      ≤ (1 + A) * (a + B) / ((a + A) * (1 + B)) := by
    have hd1 : 0 < (a + A) * (1 + γ * A) := by positivity
    have hd2 : 0 < (a + A) * (1 + B) := by positivity
    rw [div_le_div_iff₀ hd1 hd2]
    have hdiff :
        (1 + A) * (a + B) * ((a + A) * (1 + γ * A))
          - (1 + A) * (a + γ * A) * ((a + A) * (1 + B))
        = (1 + A) * (a + A) * (a - 1) * (γ * A - B) := by ring
    have hnn : 0 ≤ (1 + A) * (a + A) * (a - 1) * (γ * A - B) := by
      have h1 : 0 ≤ a - 1 := by linarith
      have h2 : 0 ≤ γ * A - B := by linarith
      positivity
    linarith
  have hB_strict : 1 < a → (1 + A) * (a + γ * A) / ((a + A) * (1 + γ * A))
      < (1 + A) * (a + B) / ((a + A) * (1 + B)) := by
    intro ha1
    have hd1 : 0 < (a + A) * (1 + γ * A) := by positivity
    have hd2 : 0 < (a + A) * (1 + B) := by positivity
    rw [div_lt_div_iff₀ hd1 hd2]
    have hdiff :
        (1 + A) * (a + B) * ((a + A) * (1 + γ * A))
          - (1 + A) * (a + γ * A) * ((a + A) * (1 + B))
        = (1 + A) * (a + A) * (a - 1) * (γ * A - B) := by ring
    have hpos : 0 < (1 + A) * (a + A) * (a - 1) * (γ * A - B) := by
      have h1 : 0 < a - 1 := by linarith
      have h2 : 0 < γ * A - B := by linarith
      positivity
    linarith
  have hle0 : kpr1Floor γ a ≤ kpr1Error γ a x y 0 := by
    unfold kpr1Floor; rw [hη0_eq]
    exact mul_le_mul_of_nonneg_left (le_trans hamgm hB_mon) (by positivity)
  have hstrict : (1 < a ∨ 0 < w) → kpr1Floor γ a < kpr1Error γ a x y w := by
    rintro (ha1 | hwpos)
    · have hlt0 : kpr1Floor γ a < kpr1Error γ a x y 0 := by
        unfold kpr1Floor; rw [hη0_eq]
        exact mul_lt_mul_of_pos_left (lt_of_le_of_lt hamgm (hB_strict ha1)) (by positivity)
      exact lt_of_lt_of_le hlt0 hle_w
    · exact lt_of_le_of_lt hle0 (kpr1_speed_monotone hγ ha0 hx hy le_rfl hwpos)
  -- Step 5: strict dominance over 1/γ² and 1/(γ a) when a > 1
  have hdom : 1 < a → 1 / γ ^ 2 < kpr1Floor γ a ∧ 1 / (γ * a) < kpr1Floor γ a := by
    intro ha1
    have hsrγ1 : 1 < Real.sqrt γ := by
      rw [Real.lt_sqrt zero_le_one]; simpa using hγ
    have hsra1 : 1 < Real.sqrt a := by
      rw [Real.lt_sqrt zero_le_one]; simpa using ha1
    have hden_pos : 0 < 1 + Real.sqrt a * Real.sqrt γ := by positivity
    unfold kpr1Floor; rw [hprod_sr, div_pow]
    constructor
    · -- 1/γ² < γ⁻¹ * ((√a + √γ)/(1 + √a √γ))² ↔ (1 + √a √γ)² < γ (√a + √γ)²
      rw [div_mul_div_comm, one_mul, div_lt_div_iff₀ (sq_pos_of_pos hγ0)
        (mul_pos hγ0 (sq_pos_of_pos hden_pos))]
      have hdiff :
          (Real.sqrt a + Real.sqrt γ) ^ 2 * γ ^ 2
            - 1 * (γ * (1 + Real.sqrt a * Real.sqrt γ) ^ 2)
          = γ * (γ - 1) * (2 * Real.sqrt a * Real.sqrt γ + γ + 1) := by
        have h1 : (Real.sqrt a + Real.sqrt γ) ^ 2 * (Real.sqrt γ ^ 2) ^ 2
              - 1 * (Real.sqrt γ ^ 2 * (1 + Real.sqrt a * Real.sqrt γ) ^ 2)
            = Real.sqrt γ ^ 2 * (Real.sqrt γ ^ 2 - 1) * (2 * Real.sqrt a * Real.sqrt γ + Real.sqrt γ ^ 2 + 1) := by
          ring
        rwa [hsqγ] at h1
      have hpos : 0 < γ * (γ - 1) * (2 * Real.sqrt a * Real.sqrt γ + γ + 1) := by
        have hγm1 : 0 < γ - 1 := by linarith
        positivity
      linarith
    · -- 1/(γ a) < γ⁻¹ * ((√a + √γ)/(1 + √a √γ))² ↔ (1 + √a √γ)² < a (√a + √γ)²
      rw [div_mul_div_comm, one_mul, div_lt_div_iff₀ (mul_pos hγ0 ha0)
        (mul_pos hγ0 (sq_pos_of_pos hden_pos))]
      have hdiff :
          (Real.sqrt a + Real.sqrt γ) ^ 2 * (γ * a)
            - 1 * (γ * (1 + Real.sqrt a * Real.sqrt γ) ^ 2)
          = γ * (a - 1) * (2 * Real.sqrt a * Real.sqrt γ + a + 1) := by
        have h1 : (Real.sqrt a + Real.sqrt γ) ^ 2 * (γ * Real.sqrt a ^ 2)
              - 1 * (γ * (1 + Real.sqrt a * Real.sqrt γ) ^ 2)
            = γ * (Real.sqrt a ^ 2 - 1) * (2 * Real.sqrt a * Real.sqrt γ + Real.sqrt a ^ 2 + 1) := by
          ring
        rwa [hsqa] at h1
      have hpos : 0 < γ * (a - 1) * (2 * Real.sqrt a * Real.sqrt γ + a + 1) := by
        have ham1 : 0 < a - 1 := by linarith
        positivity
      linarith
  exact ⟨le_trans hle0 hle_w, hstrict, hdom⟩

/-- **Theorem 5 (Exact sharpness of the 1-stage error floor)**:
Setting `y* = √(a / γ)` and `w = 0`, the 1-stage Hopfield–Ninio error converges to `kpr1Floor γ a`
as `x → 0⁺`: `Tendsto (fun x => kpr1Error γ a x (√(a / γ)) 0) (nhds 0) (nhds (kpr1Floor γ a))`. -/
theorem kpr1_floor_sharp {γ a : ℝ} (hγ : 1 < γ) (ha : 1 ≤ a) :
    Filter.Tendsto (fun x => kpr1Error γ a x (Real.sqrt (a / γ)) 0)
      (nhds 0) (nhds (kpr1Floor γ a)) := by
  have hγ0 : 0 < γ := by linarith
  have ha0 : 0 < a := by linarith
  set y : ℝ := Real.sqrt (a / γ)
  have hy_pos : 0 < y := Real.sqrt_pos.mpr (div_pos ha0 hγ0)
  have hy_eq : y = Real.sqrt a / Real.sqrt γ := Real.sqrt_div (le_of_lt ha0) γ
  have hcont : ContinuousAt (fun x => kpr1Error γ a x y 0) 0 := by
    unfold kpr1Error
    have hd1 : a + y * (1 + (0 : ℝ)) ≠ 0 := ne_of_gt (by positivity)
    have hd2 : (γ + (0 : ℝ)) * (γ * y + 0) + γ ≠ 0 := ne_of_gt (by positivity)
    fun_prop (disch := assumption)
  have hat0 : kpr1Error γ a 0 y 0 = kpr1Floor γ a := by
    unfold kpr1Error kpr1Floor
    rw [hy_eq, Real.sqrt_mul (le_of_lt ha0) γ]
    set sγ := Real.sqrt γ
    set sa := Real.sqrt a
    have hsγ_ne : sγ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hγ0)
    have hsqγ' : γ = sγ ^ 2 := (Real.sq_sqrt (le_of_lt hγ0)).symm
    have hsqa' : a = sa ^ 2 := (Real.sq_sqrt (le_of_lt ha0)).symm
    have hsγ_pos : 0 < sγ := Real.sqrt_pos.mpr hγ0
    have hsa_pos : 0 < sa := Real.sqrt_pos.mpr ha0
    rw [hsqγ', hsqa']
    have hd1 : sa ^ 2 + sa / sγ * (1 + 0) ≠ 0 := ne_of_gt (by positivity)
    have hd2 : (sγ ^ 2 + 0) * (sγ ^ 2 * (sa / sγ) + 0) + sγ ^ 2 ≠ 0 := ne_of_gt (by positivity)
    have hd3 : 1 + sa * sγ ≠ 0 := ne_of_gt (by positivity)
    field_simp [ne_of_gt hsγ_pos, hd1, hd2, hd3]
    ring
  simpa [hat0] using hcont.tendsto

/-- **Theorem 6 (Hopfield impossibility & exact minimum cycle affinity)**:
If a 1-stage Hopfield–Ninio network with binding discrimination `γ > 1` and cycle affinity
`F ≥ 0` (`a = exp F`) achieves error `η(γ, exp F; x, y, w) ≤ η_req < 1 / γ`, then:
1. **(Hard Hopfield ceiling):** `1 / γ² < η_req` (no finite affinity can reach `1 / γ²`),
2. **(Exact minimum thermodynamic cost):**
   `F > 2 * ln((√γ - √(γ η_req)) / (γ √η_req - 1))`. -/
theorem kpr1_min_affinity {γ F x y w η_req : ℝ}
    (hγ : 1 < γ) (hF : 0 ≤ F) (hx : 0 < x) (hy : 0 < y) (hw : 0 ≤ w)
    (hη_pos : 0 < η_req) (hη_lt : η_req < 1 / γ)
    (hach : kpr1Error γ (Real.exp F) x y w ≤ η_req) :
    1 / γ ^ 2 < η_req
      ∧ 2 * Real.log ((Real.sqrt γ - Real.sqrt (γ * η_req)) / (γ * Real.sqrt η_req - 1)) < F := by
  have hγ0 : 0 < γ := by linarith
  have ha_ge1 : 1 ≤ Real.exp F := Real.one_le_exp hF
  have ha_gt1 : 1 < Real.exp F := by
    by_contra hle
    push Not at hle
    have ha1 : Real.exp F = 1 := le_antisymm hle ha_ge1
    rw [ha1] at hach
    have hge : 1 / γ ≤ kpr1Error γ 1 x y w := by
      rcases eq_or_lt_of_le hw with rfl | hwpos
      · rw [(kpr1_equilibrium_identity (w := 0) hγ hx hy).1]
      · exact le_of_lt ((kpr1_equilibrium_identity (w := w) hγ hx hy).2 hwpos)
    linarith
  have hfloor := kpr1_exact_error_floor hγ ha_ge1 hx hy hw
  have hfl_lt : kpr1Floor γ (Real.exp F) < η_req :=
    lt_of_lt_of_le (hfloor.2.1 (Or.inl ha_gt1)) hach
  have hhopfield : 1 / γ ^ 2 < η_req := lt_trans (hfloor.2.2 ha_gt1).1 hfl_lt
  refine ⟨hhopfield, ?_⟩
  -- Rearrange kpr1Floor γ (exp F) < η_req
  set s := Real.sqrt (γ * η_req)
  set srγ := Real.sqrt γ
  set sra := Real.sqrt (Real.exp F)
  have hsrγ_pos : 0 < srγ := Real.sqrt_pos.mpr hγ0
  have hsra_pos : 0 < sra := Real.sqrt_pos.mpr (Real.exp_pos F)
  have hs_pos : 0 < s := Real.sqrt_pos.mpr (mul_pos hγ0 hη_pos)
  have hs_lt1 : s < 1 := by
    dsimp only [s]
    rw [Real.sqrt_lt' zero_lt_one]
    have h1 := (lt_div_iff₀ hγ0).mp hη_lt
    linarith
  have hsrγ_gt1 : 1 < srγ := by
    dsimp only [srγ]; rw [Real.lt_sqrt zero_le_one]; simpa using hγ
  have hnum_pos : 0 < srγ - s := by linarith
  have hden_eq : γ * Real.sqrt η_req - 1 = s * srγ - 1 := by
    dsimp only [s, srγ]
    rw [Real.sqrt_mul (le_of_lt hγ0) η_req]
    have hsq : Real.sqrt γ * Real.sqrt γ = γ := Real.mul_self_sqrt (le_of_lt hγ0)
    calc γ * Real.sqrt η_req - 1
        = (Real.sqrt γ * Real.sqrt γ) * Real.sqrt η_req - 1 := by rw [hsq]
      _ = Real.sqrt γ * Real.sqrt η_req * Real.sqrt γ - 1 := by ring
  have hden_pos : 0 < γ * Real.sqrt η_req - 1 := by
    have h1 : 1 / γ < Real.sqrt η_req := by
      rw [Real.lt_sqrt (by positivity)]
      simpa [div_pow] using hhopfield
    have h2 := (div_lt_iff₀ hγ0).mp h1
    linarith
  have hsq_lt : ((sra + srγ) / (1 + sra * srγ)) ^ 2 < s ^ 2 := by
    have hfl_eq : kpr1Floor γ (Real.exp F) = (1 / γ) * ((sra + srγ) / (1 + sra * srγ)) ^ 2 := by
      unfold kpr1Floor; dsimp only [sra, srγ]; rw [Real.sqrt_mul (le_of_lt (Real.exp_pos F)) γ]
    rw [hfl_eq] at hfl_lt
    have hs2 : s ^ 2 = γ * η_req := Real.sq_sqrt (le_of_lt (mul_pos hγ0 hη_pos))
    have hmul := mul_lt_mul_of_pos_left hfl_lt hγ0
    have hcancel : γ * ((1 / γ) * ((sra + srγ) / (1 + sra * srγ)) ^ 2)
        = ((sra + srγ) / (1 + sra * srγ)) ^ 2 := by field_simp [ne_of_gt hγ0]
    linarith
  have hlin_lt : (sra + srγ) / (1 + sra * srγ) < s := by
    have h1 := Real.sqrt_lt_sqrt (sq_nonneg _) hsq_lt
    rw [Real.sqrt_sq (by positivity), Real.sqrt_sq (le_of_lt hs_pos)] at h1
    exact h1
  have hmul_lt : sra + srγ < s * (1 + sra * srγ) :=
    (div_lt_iff₀ (by positivity)).mp hlin_lt
  have hsra_gt : (srγ - s) / (γ * Real.sqrt η_req - 1) < sra := by
    rw [div_lt_iff₀ hden_pos, hden_eq]
    nlinarith
  have hlog := Real.log_lt_log (div_pos hnum_pos hden_pos) hsra_gt
  have hlog_sra : Real.log sra = F / 2 := by
    dsimp only [sra]
    have hsq : Real.sqrt (Real.exp F) = Real.exp (F / 2) := by
      rw [Real.sqrt_eq_iff_eq_sq (le_of_lt (Real.exp_pos _)) (le_of_lt (Real.exp_pos _)),
        sq, ← Real.exp_add]
      congr 1; ring
    rw [hsq, Real.log_exp]
  rw [hlog_sra] at hlog
  linarith

/-! ### Part 2: Exact `M`-Checkpoint Yield–Error Pareto Frontier & Universal `Y^(γ - 1)` Law -/

/-- Exact error ratio `η(f) = ∏_{j : Fin M} (γ - (γ - 1) f_j)⁻¹` of an `M`-checkpoint
irreversible proofreading cascade with stage forward-commitment probabilities `f_j ∈ (0, 1]`. -/
noncomputable def cascadeError {M : ℕ} (γ : ℝ) (f : Fin M → ℝ) : ℝ :=
  ∏ j : Fin M, (γ - (γ - 1) * f j)⁻¹

/-- Overall cognate yield `Y(f) = ∏_{j : Fin M} f_j`. -/
def cascadeYield {M : ℕ} (f : Fin M → ℝ) : ℝ :=
  ∏ j : Fin M, f j

private lemma cascadeYield_le_one {M : ℕ} {f : Fin M → ℝ}
    (hf0 : ∀ j, 0 < f j) (hf1 : ∀ j, f j ≤ 1) : cascadeYield f ≤ 1 := by
  unfold cascadeYield
  induction (Finset.univ : Finset (Fin M)) using Finset.cons_induction with
  | empty => simp
  | cons a s ha ih =>
    rw [Finset.prod_cons]
    have hs_nn : 0 ≤ ∏ x ∈ s, f x := Finset.prod_nonneg fun x _ => le_of_lt (hf0 x)
    calc f a * ∏ x ∈ s, f x ≤ 1 * 1 := mul_le_mul (hf1 a) ih hs_nn zero_le_one
      _ = 1 := one_mul 1

/-- Strict tangent-line concavity of `h(t) = ln(γ - (γ - 1) e^t)` on `(-∞, 0]`. -/
private lemma log_stage_denom_strict_tangent {γ t₀ t : ℝ} (hγ : 1 < γ) (ht₀ : t₀ ≤ 0) (ht : t ≤ 0) :
    Real.log (γ - (γ - 1) * Real.exp t)
      ≤ Real.log (γ - (γ - 1) * Real.exp t₀)
        + (-((γ - 1) * Real.exp t₀) / (γ - (γ - 1) * Real.exp t₀)) * (t - t₀)
    ∧ (t ≠ t₀ →
        Real.log (γ - (γ - 1) * Real.exp t)
          < Real.log (γ - (γ - 1) * Real.exp t₀)
            + (-((γ - 1) * Real.exp t₀) / (γ - (γ - 1) * Real.exp t₀)) * (t - t₀)) := by
  have hden_pos : ∀ z : ℝ, z ≤ 0 → 0 < γ - (γ - 1) * Real.exp z := fun z hz => by
    have he1 : Real.exp z ≤ 1 := Real.exp_le_one_iff.mpr hz
    nlinarith
  let h : ℝ → ℝ := fun z => Real.log (γ - (γ - 1) * Real.exp z)
  let h' : ℝ → ℝ := fun z => -((γ - 1) * Real.exp z) / (γ - (γ - 1) * Real.exp z)
  have hh_deriv : ∀ z : ℝ, z ≤ 0 → HasDerivAt h (h' z) z := fun z hz => by
    have h1 : HasDerivAt (fun x => γ - (γ - 1) * Real.exp x) (-((γ - 1) * Real.exp z)) z := by
      have he := (Real.hasDerivAt_exp z).const_mul (γ - 1)
      simpa using he.const_sub γ
    exact h1.log (ne_of_gt (hden_pos z hz))
  have hh'_anti : ∀ x y : ℝ, x ≤ 0 → y ≤ 0 → x < y → h' y < h' x := by
    intro x y hx hy hxy
    dsimp only [h']
    have hdx : 0 < γ - (γ - 1) * Real.exp x := hden_pos x hx
    have hdy : 0 < γ - (γ - 1) * Real.exp y := hden_pos y hy
    rw [div_lt_div_iff₀ hdy hdx]
    have hexp_lt : Real.exp x < Real.exp y := Real.exp_lt_exp.mpr hxy
    have hdiff :
        -((γ - 1) * Real.exp x) * (γ - (γ - 1) * Real.exp y)
          - -((γ - 1) * Real.exp y) * (γ - (γ - 1) * Real.exp x)
        = γ * (γ - 1) * (Real.exp y - Real.exp x) := by ring
    have hpos : 0 < γ * (γ - 1) * (Real.exp y - Real.exp x) := by
      have hγ0 : 0 < γ := by linarith
      have hγm1 : 0 < γ - 1 := by linarith
      have hed : 0 < Real.exp y - Real.exp x := by linarith
      positivity
    linarith
  have hstrict : t ≠ t₀ → h t < h t₀ + h' t₀ * (t - t₀) := by
    intro hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · -- t < t₀: MVT on [t, t₀] gives c ∈ (t, t₀) with (h t₀ - h t)/(t₀ - t) = h' c > h' t₀
      have hcont : ContinuousOn h (Set.Icc t t₀) := fun z hz =>
        (hh_deriv z (le_trans hz.2 ht₀)).continuousAt.continuousWithinAt
      have hdiff : DifferentiableOn ℝ h (Set.Ioo t t₀) := fun z hz =>
        (hh_deriv z (le_trans (le_of_lt hz.2) ht₀)).differentiableAt.differentiableWithinAt
      obtain ⟨c, hc_mem, hc_eq⟩ := exists_deriv_eq_slope h hlt hcont hdiff
      have hc0 : c ≤ 0 := le_trans (le_of_lt hc_mem.2) ht₀
      have hdc : deriv h c = h' c := (hh_deriv c hc0).deriv
      have hgt' : h' t₀ < h' c := hh'_anti c t₀ hc0 ht₀ hc_mem.2
      rw [hdc] at hc_eq
      have hslope : h' t₀ < (h t₀ - h t) / (t₀ - t) := by linarith
      have hmul := (lt_div_iff₀ (sub_pos.mpr hlt)).mp hslope
      linarith
    · -- t₀ < t: MVT on [t₀, t] gives c ∈ (t₀, t) with (h t - h t₀)/(t - t₀) = h' c < h' t₀
      have hcont : ContinuousOn h (Set.Icc t₀ t) := fun z hz =>
        (hh_deriv z (le_trans hz.2 ht)).continuousAt.continuousWithinAt
      have hdiff : DifferentiableOn ℝ h (Set.Ioo t₀ t) := fun z hz =>
        (hh_deriv z (le_trans (le_of_lt hz.2) ht)).differentiableAt.differentiableWithinAt
      obtain ⟨c, hc_mem, hc_eq⟩ := exists_deriv_eq_slope h hgt hcont hdiff
      have hc0 : c ≤ 0 := le_trans (le_of_lt hc_mem.2) ht
      have hdc : deriv h c = h' c := (hh_deriv c hc0).deriv
      have hlt' : h' c < h' t₀ := hh'_anti t₀ c ht₀ hc0 hc_mem.1
      rw [hdc] at hc_eq
      have hslope : (h t - h t₀) / (t - t₀) < h' t₀ := by linarith
      have hmul := (div_lt_iff₀ (sub_pos.mpr hgt)).mp hslope
      linarith
  refine ⟨?_, hstrict⟩
  by_cases heq : t = t₀
  · subst heq; simp
  · exact le_of_lt (hstrict heq)

/-- **Theorem 7 (Exact `M`-checkpoint yield–error Pareto frontier & equal-allocation optimality)**:
For every `M ≥ 1`, binding discrimination `γ > 1`, and stage yields `f : Fin M → (0, 1]` with
total cognate yield `Y = ∏ j, f j`:
1. `cascadeError γ f ≥ ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹`,
2. Exact equality holds **if and only if** `f j = Y ^ (1 / (M : ℝ))` for every `j : Fin M`. -/
theorem kpr_cascade_pareto_frontier {M : ℕ} (hM : 0 < M) {γ : ℝ} (hγ : 1 < γ)
    {f : Fin M → ℝ} (hf0 : ∀ j, 0 < f j) (hf1 : ∀ j, f j ≤ 1) :
    let Y := cascadeYield f
    let fbar := Y ^ (1 / (M : ℝ))
    ((γ - (γ - 1) * fbar) ^ M)⁻¹ ≤ cascadeError γ f
      ∧ (cascadeError γ f = ((γ - (γ - 1) * fbar) ^ M)⁻¹ ↔ ∀ j : Fin M, f j = fbar) := by
  intro Y fbar
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hY_pos : 0 < Y := Finset.prod_pos fun j _ => hf0 j
  have hY_le1 : Y ≤ 1 := cascadeYield_le_one hf0 hf1
  have hfbar_pos : 0 < fbar := Real.rpow_pos_of_pos hY_pos _
  have hfbar_le1 : fbar ≤ 1 := Real.rpow_le_one (le_of_lt hY_pos) hY_le1 (by positivity)
  have hden_f : ∀ j, 0 < γ - (γ - 1) * f j := fun j => by nlinarith [hf1 j]
  have hden_bar : 0 < γ - (γ - 1) * fbar := by nlinarith
  let t : Fin M → ℝ := fun j => Real.log (f j)
  let t₀ : ℝ := Real.log fbar
  have ht_le0 : ∀ j, t j ≤ 0 := fun j => Real.log_nonpos (le_of_lt (hf0 j)) (hf1 j)
  have ht₀_le0 : t₀ ≤ 0 := Real.log_nonpos (le_of_lt hfbar_pos) hfbar_le1
  have hexp_t : ∀ j, Real.exp (t j) = f j := fun j => Real.exp_log (hf0 j)
  have hexp_t₀ : Real.exp t₀ = fbar := Real.exp_log hfbar_pos
  have hsum_t : ∑ j : Fin M, t j = (M : ℝ) * t₀ := by
    have hlogY : Real.log Y = ∑ j : Fin M, t j := by
      dsimp only [Y, t, cascadeYield]
      exact Real.log_prod fun j _ => ne_of_gt (hf0 j)
    have ht₀_eq : t₀ = (1 / (M : ℝ)) * Real.log Y := by
      dsimp only [t₀, fbar]
      rw [Real.log_rpow hY_pos]
    rw [ht₀_eq, ← hlogY]
    field_simp [ne_of_gt hM_pos]
  let slope : ℝ := -((γ - 1) * fbar) / (γ - (γ - 1) * fbar)
  have hpoint : ∀ j : Fin M,
      Real.log (γ - (γ - 1) * f j)
        ≤ Real.log (γ - (γ - 1) * fbar) + slope * (t j - t₀) := fun j => by
    have h := (log_stage_denom_strict_tangent hγ ht₀_le0 (ht_le0 j)).1
    rwa [hexp_t j, hexp_t₀] at h
  have hpoint_strict : ∀ j : Fin M, f j ≠ fbar →
      Real.log (γ - (γ - 1) * f j)
        < Real.log (γ - (γ - 1) * fbar) + slope * (t j - t₀) := fun j hne => by
    have htne : t j ≠ t₀ := fun heq => hne (by rw [← hexp_t j, ← hexp_t₀, heq])
    have h := (log_stage_denom_strict_tangent hγ ht₀_le0 (ht_le0 j)).2 htne
    rwa [hexp_t j, hexp_t₀] at h
  have hsum_zero : ∑ j : Fin M, slope * (t j - t₀) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, hsum_t, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, sub_self, mul_zero]
  have hlog_sum_le : ∑ j : Fin M, Real.log (γ - (γ - 1) * f j)
      ≤ (M : ℝ) * Real.log (γ - (γ - 1) * fbar) := by
    calc ∑ j : Fin M, Real.log (γ - (γ - 1) * f j)
        ≤ ∑ j : Fin M, (Real.log (γ - (γ - 1) * fbar) + slope * (t j - t₀)) :=
          Finset.sum_le_sum fun j _ => hpoint j
      _ = (M : ℝ) * Real.log (γ - (γ - 1) * fbar) + 0 := by
          rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, hsum_zero]
      _ = (M : ℝ) * Real.log (γ - (γ - 1) * fbar) := add_zero _
  have hprod_le : ∏ j : Fin M, (γ - (γ - 1) * f j) ≤ (γ - (γ - 1) * fbar) ^ M := by
    have h1 := Real.exp_le_exp.mpr hlog_sum_le
    rw [← Real.log_prod (fun j _ => ne_of_gt (hden_f j)),
      Real.exp_log (Finset.prod_pos fun j _ => hden_f j),
      ← Real.log_pow, Real.exp_log (pow_pos hden_bar M)] at h1
    exact h1
  have herr_eq : cascadeError γ f = (∏ j : Fin M, (γ - (γ - 1) * f j))⁻¹ := by
    unfold cascadeError; rw [Finset.prod_inv_distrib]
  have hbound : ((γ - (γ - 1) * fbar) ^ M)⁻¹ ≤ cascadeError γ f := by
    rw [herr_eq]
    exact (inv_le_inv₀ (pow_pos hden_bar M) (Finset.prod_pos fun j _ => hden_f j)).mpr hprod_le
  refine ⟨hbound, ?_⟩
  constructor
  · intro heq
    by_contra hnot
    push Not at hnot
    obtain ⟨j₀, hj₀⟩ := hnot
    have hlog_strict : ∑ j : Fin M, Real.log (γ - (γ - 1) * f j)
        < (M : ℝ) * Real.log (γ - (γ - 1) * fbar) := by
      calc ∑ j : Fin M, Real.log (γ - (γ - 1) * f j)
          < ∑ j : Fin M, (Real.log (γ - (γ - 1) * fbar) + slope * (t j - t₀)) :=
            Finset.sum_lt_sum (fun j _ => hpoint j) ⟨j₀, Finset.mem_univ j₀, hpoint_strict j₀ hj₀⟩
        _ = (M : ℝ) * Real.log (γ - (γ - 1) * fbar) := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, hsum_zero, add_zero]
    have hprod_lt : ∏ j : Fin M, (γ - (γ - 1) * f j) < (γ - (γ - 1) * fbar) ^ M := by
      have h1 := Real.exp_lt_exp.mpr hlog_strict
      rw [← Real.log_prod (fun j _ => ne_of_gt (hden_f j)),
        Real.exp_log (Finset.prod_pos fun j _ => hden_f j),
        ← Real.log_pow, Real.exp_log (pow_pos hden_bar M)] at h1
      exact h1
    have herr_gt : ((γ - (γ - 1) * fbar) ^ M)⁻¹ < cascadeError γ f := by
      rw [herr_eq]
      exact (inv_lt_inv₀ (pow_pos hden_bar M) (Finset.prod_pos fun j _ => hden_f j)).mpr hprod_lt
    linarith
  · intro hall
    rw [herr_eq]
    congr 1
    calc ∏ j : Fin M, (γ - (γ - 1) * f j)
        = ∏ _j : Fin M, (γ - (γ - 1) * fbar) := Finset.prod_congr rfl fun j _ => by rw [hall j]
      _ = (γ - (γ - 1) * fbar) ^ M := by simp

/-- **Theorem 8 (Exact finite-`M` cognate yield ceiling & minimum futile-cycling waste)**:
If an `M`-checkpoint proofreading cascade (`M ≥ 1`, `γ > 1`) achieves error
`cascadeError γ f ≤ η` with `γ⁻ᴹ < η ≤ 1`, then:
1. `cascadeYield f ≤ ((γ - η ^ (-(1 / (M : ℝ)))) / (γ - 1)) ^ M`,
2. Futile-cycling cost `1 / cascadeYield f - 1 ≥ ((γ - 1) / (γ - η ^ (-(1 / (M : ℝ))))) ^ M - 1`. -/
theorem kpr_yield_waste_bounds {M : ℕ} (hM : 0 < M) {γ η : ℝ} (hγ : 1 < γ)
    {f : Fin M → ℝ} (hf0 : ∀ j, 0 < f j) (hf1 : ∀ j, f j ≤ 1)
    (hη_lo : (γ ^ M)⁻¹ < η) (hach : cascadeError γ f ≤ η) :
    let Y := cascadeYield f
    let r := η ^ (-(1 / (M : ℝ)))
    Y ≤ ((γ - r) / (γ - 1)) ^ M
      ∧ ((γ - 1) / (γ - r)) ^ M - 1 ≤ 1 / Y - 1 := by
  intro Y r
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hγ0 : 0 < γ := by linarith
  have hγm1 : 0 < γ - 1 := by linarith
  have hY_pos : 0 < Y := Finset.prod_pos fun j _ => hf0 j
  have hY_le1 : Y ≤ 1 := cascadeYield_le_one hf0 hf1
  have hfbar_pos : 0 < Y ^ (1 / (M : ℝ)) := Real.rpow_pos_of_pos hY_pos _
  have hfbar_le1 : Y ^ (1 / (M : ℝ)) ≤ 1 :=
    Real.rpow_le_one (le_of_lt hY_pos) hY_le1 (by positivity)
  have hden_bar : 0 < γ - (γ - 1) * Y ^ (1 / (M : ℝ)) := by nlinarith
  have hη_pos : 0 < η := lt_trans (inv_pos.mpr (pow_pos hγ0 M)) hη_lo
  have hpar := (kpr_cascade_pareto_frontier hM hγ hf0 hf1).1
  have hle_η : ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹ ≤ η := le_trans hpar hach
  have hinv_le : η⁻¹ ≤ (γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M :=
    (inv_le_comm₀ hη_pos (pow_pos hden_bar M)).mpr hle_η
  have hr_eq : r = (η⁻¹) ^ (1 / (M : ℝ)) := by
    dsimp only [r]
    rw [Real.rpow_neg (le_of_lt hη_pos), Real.inv_rpow (le_of_lt hη_pos)]
  have hr_le : r ≤ γ - (γ - 1) * Y ^ (1 / (M : ℝ)) := by
    rw [hr_eq]
    have h1 := Real.rpow_le_rpow (inv_nonneg.mpr (le_of_lt hη_pos)) hinv_le (by positivity : (0 : ℝ) ≤ 1 / (M : ℝ))
    rwa [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hden_bar),
      mul_one_div_cancel (ne_of_gt hM_pos), Real.rpow_one] at h1
  have hr_lt_γ : r < γ := by
    rw [hr_eq]
    have hinv_lt : η⁻¹ < γ ^ M := (inv_lt_comm₀ hη_pos (pow_pos hγ0 M)).mpr hη_lo
    have h1 := Real.rpow_lt_rpow (inv_nonneg.mpr (le_of_lt hη_pos)) hinv_lt (one_div_pos.mpr hM_pos)
    rwa [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hγ0),
      mul_one_div_cancel (ne_of_gt hM_pos), Real.rpow_one] at h1
  have hfbar_le : Y ^ (1 / (M : ℝ)) ≤ (γ - r) / (γ - 1) := by
    rw [le_div_iff₀ hγm1]; linarith
  have hY_le : Y ≤ ((γ - r) / (γ - 1)) ^ M := by
    have hpow := pow_le_pow_left₀ (le_of_lt hfbar_pos) hfbar_le M
    have hY_eq : (Y ^ (1 / (M : ℝ))) ^ M = Y := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hY_pos),
        one_div_mul_cancel (ne_of_gt hM_pos), Real.rpow_one]
    rwa [hY_eq] at hpow
  have hbase_pos : 0 < (γ - r) / (γ - 1) := div_pos (by linarith) hγm1
  have hwaste : ((γ - 1) / (γ - r)) ^ M - 1 ≤ 1 / Y - 1 := by
    have hinv := (one_div_le_one_div (pow_pos hbase_pos M) hY_pos).mpr hY_le
    have hrew : 1 / ((γ - r) / (γ - 1)) ^ M = ((γ - 1) / (γ - r)) ^ M := by
      rw [one_div, ← inv_pow, inv_div]
    linarith
  exact ⟨hY_le, hwaste⟩

/-- **Theorem 9 (Universal stage-independent yield–error inequality)**:
For EVERY number of proofreading checkpoints `M ≥ 1`, EVERY discrimination factor `γ > 1`,
and EVERY stage yield profile `f : Fin M → (0, 1]` with total cognate yield `Y = ∏ j, f j`:
1. `Y ^ (γ - 1) ≤ ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹ ≤ cascadeError γ f`,
2. `Y ≤ (cascadeError γ f) ^ (1 / (γ - 1))`,
3. `1 / Y ≥ (cascadeError γ f) ^ (-(1 / (γ - 1)))`. -/
theorem kpr_universal_yield_error_law {M : ℕ} (hM : 0 < M) {γ : ℝ} (hγ : 1 < γ)
    {f : Fin M → ℝ} (hf0 : ∀ j, 0 < f j) (hf1 : ∀ j, f j ≤ 1) :
    let Y := cascadeYield f
    let η := cascadeError γ f
    Y ^ (γ - 1) ≤ ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹
      ∧ Y ^ (γ - 1) ≤ η
      ∧ Y ≤ η ^ (1 / (γ - 1))
      ∧ η ^ (-(1 / (γ - 1))) ≤ 1 / Y := by
  intro Y η
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hγm1 : 0 < γ - 1 := by linarith
  have hY_pos : 0 < Y := Finset.prod_pos fun j _ => hf0 j
  have hY_le1 : Y ≤ 1 := cascadeYield_le_one hf0 hf1
  have hfbar_pos : 0 < Y ^ (1 / (M : ℝ)) := Real.rpow_pos_of_pos hY_pos _
  have hfbar_le1 : Y ^ (1 / (M : ℝ)) ≤ 1 :=
    Real.rpow_le_one (le_of_lt hY_pos) hY_le1 (by positivity)
  have hden_bar : 0 < γ - (γ - 1) * Y ^ (1 / (M : ℝ)) := by nlinarith
  -- Key step: γ - (γ - 1) * e^{-x} ≤ e^{(γ - 1) x} for x = -ln(Y) / M ≥ 0!
  let x : ℝ := -Real.log Y / (M : ℝ)
  have hx_nn : 0 ≤ x := div_nonneg (neg_nonneg.mpr (Real.log_nonpos (le_of_lt hY_pos) hY_le1)) (le_of_lt hM_pos)
  have hfbar_eq : Y ^ (1 / (M : ℝ)) = Real.exp (-x) := by
    rw [Real.rpow_def_of_pos hY_pos]; congr 1; dsimp only [x]; ring
  have hstep1 : 1 - Real.exp (-x) ≤ x := by
    have := Real.add_one_le_exp (-x); linarith
  have hstep2 : 1 + (γ - 1) * x ≤ Real.exp ((γ - 1) * x) := by
    linarith [Real.add_one_le_exp ((γ - 1) * x)]
  have hbase_le : γ - (γ - 1) * Y ^ (1 / (M : ℝ)) ≤ Real.exp ((γ - 1) * x) := by
    rw [hfbar_eq]
    have : (γ - 1) * (1 - Real.exp (-x)) ≤ (γ - 1) * x :=
      mul_le_mul_of_nonneg_left hstep1 (le_of_lt hγm1)
    linarith
  have hpow_le : (γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M ≤ (Y ^ (γ - 1))⁻¹ := by
    have h1 := pow_le_pow_left₀ (le_of_lt hden_bar) hbase_le M
    have hexp_pow : Real.exp ((γ - 1) * x) ^ M = (Y ^ (γ - 1))⁻¹ := by
      rw [← Real.exp_nat_mul, Real.rpow_def_of_pos hY_pos, ← Real.exp_neg]
      congr 1; dsimp only [x]; field_simp [ne_of_gt hM_pos]
    rwa [hexp_pow] at h1
  have huniv1 : Y ^ (γ - 1) ≤ ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹ := by
    have h := (inv_le_inv₀ (inv_pos.mpr (Real.rpow_pos_of_pos hY_pos _)) (pow_pos hden_bar M)).mpr hpow_le
    rwa [inv_inv] at h
  have hpar := (kpr_cascade_pareto_frontier hM hγ hf0 hf1).1
  have huniv2 : Y ^ (γ - 1) ≤ η := le_trans huniv1 hpar
  have hη_pos : 0 < η := lt_of_lt_of_le (Real.rpow_pos_of_pos hY_pos _) huniv2
  have hY_le : Y ≤ η ^ (1 / (γ - 1)) := by
    have h1 := Real.rpow_le_rpow (le_of_lt (Real.rpow_pos_of_pos hY_pos _)) huniv2 (by positivity : (0 : ℝ) ≤ 1 / (γ - 1))
    rwa [← Real.rpow_mul (le_of_lt hY_pos), mul_one_div_cancel (ne_of_gt hγm1), Real.rpow_one] at h1
  have hinv_le : η ^ (-(1 / (γ - 1))) ≤ 1 / Y := by
    rw [Real.rpow_neg (le_of_lt hη_pos), one_div]
    simpa [one_div] using (inv_le_inv₀ (Real.rpow_pos_of_pos hη_pos _) hY_pos).mpr hY_le
  exact ⟨huniv1, huniv2, hY_le, hinv_le⟩

/-- **Theorem 10 (Exact asymptotic attainment of `Y^(γ - 1)` as `M → ∞`)**:
For every discrimination factor `γ > 1` and target yield `Y ∈ (0, 1]`, the `M`-checkpoint Pareto
frontier converges to the universal inequality `Y^(γ - 1)` as `M → ∞`. -/
theorem kpr_pareto_tendsto_universal {γ Y : ℝ} (hγ : 1 < γ) (hY0 : 0 < Y) (hY1 : Y ≤ 1) :
    Filter.Tendsto
      (fun M : ℕ => ((γ - (γ - 1) * Y ^ (1 / (M : ℝ))) ^ M)⁻¹)
      Filter.atTop (nhds (Y ^ (γ - 1))) := by
  let u : ℝ → ℝ := fun z => Real.log (γ - (γ - 1) * Real.exp (Real.log Y * z))
  have hu0 : u 0 = 0 := by simp [u]
  have hu_deriv : HasDerivAt u (-((γ - 1) * Real.log Y)) 0 := by
    have hlin : HasDerivAt (fun z : ℝ => Real.log Y * z) (Real.log Y) 0 := by
      simpa using (hasDerivAt_id' (0 : ℝ)).const_mul (Real.log Y)
    have hexp : HasDerivAt (fun z : ℝ => Real.exp (Real.log Y * z)) (Real.log Y) 0 := by
      simpa using hlin.exp
    have hsub : HasDerivAt (fun z : ℝ => γ - (γ - 1) * Real.exp (Real.log Y * z))
        (-((γ - 1) * Real.log Y)) 0 := by
      simpa using (hexp.const_mul (γ - 1)).const_sub γ
    have hval : γ - (γ - 1) * Real.exp (Real.log Y * 0) = 1 := by simp
    have hlog := hsub.log (by rw [hval]; norm_num)
    simpa [u, hval] using hlog
  have hslope := hu_deriv.tendsto_slope_zero_right
  -- Compose with M ↦ (M : ℝ)⁻¹ → 0⁺ along Filter.atTop
  have hinv_tendsto : Filter.Tendsto (fun M : ℕ => ((M : ℝ)⁻¹)) Filter.atTop (nhdsWithin 0 (Set.Ioi 0)) := by
    rw [tendsto_nhdsWithin_iff]
    refine ⟨tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop, ?_⟩
    rw [Filter.eventually_atTop]
    exact ⟨1, fun M hM => Set.mem_Ioi.mpr (inv_pos.mpr (Nat.cast_pos.mpr hM))⟩
  have hlog_lim : Filter.Tendsto
      (fun M : ℕ => (M : ℝ) * Real.log (γ - (γ - 1) * Y ^ (1 / (M : ℝ))))
      Filter.atTop (nhds (-((γ - 1) * Real.log Y))) := by
    have hcomp := hslope.comp hinv_tendsto
    refine hcomp.congr' ?_
    rw [Filter.eventuallyEq_iff_exists_mem]
    refine ⟨Set.Ici 1, Filter.Ici_mem_atTop 1, fun M (hM : 1 ≤ M) => ?_⟩
    simp only [Function.comp_apply, zero_add, hu0, sub_zero, smul_eq_mul, inv_inv]
    dsimp only [u]
    rw [Real.rpow_def_of_pos hY0, one_div]
  have hexp_lim : Filter.Tendsto
      (fun M : ℕ => Real.exp (-((M : ℝ) * Real.log (γ - (γ - 1) * Y ^ (1 / (M : ℝ))))))
      Filter.atTop (nhds (Y ^ (γ - 1))) := by
    have h := (Real.continuous_exp.tendsto _).comp hlog_lim.neg
    have htarget : Real.exp (-(-((γ - 1) * Real.log Y))) = Y ^ (γ - 1) := by
      rw [neg_neg, Real.rpow_def_of_pos hY0, mul_comm]
    rwa [htarget] at h
  refine hexp_lim.congr' ?_
  rw [Filter.eventuallyEq_iff_exists_mem]
  refine ⟨Set.Ici 1, Filter.Ici_mem_atTop 1, fun M (hM : 1 ≤ M) => ?_⟩
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hfbar_le1 : Y ^ (1 / (M : ℝ)) ≤ 1 := Real.rpow_le_one (le_of_lt hY0) hY1 (by positivity)
  have hden_pos : 0 < γ - (γ - 1) * Y ^ (1 / (M : ℝ)) := by nlinarith
  dsimp only
  rw [Real.exp_neg, ← Real.log_pow, Real.exp_log (pow_pos hden_pos M)]

/-! ### Part 3: Stage factor from the splitting probabilities

What is proved: if a checkpoint commits with probability `kf / (kf + kd)` (cognate) or
`kf / (kf + γ kd)` (non-cognate), then the ratio of the two is `(γ - (γ - 1) f)⁻¹`, and the
cascade ratio is the product of these factors. These splitting probabilities are the definitions
`stageCommit` and `stageCommitWrong`; they are the exit probabilities of a competition between a
forward and a discard exponential clock, but that Markov-chain fact is not formalized here.
Modelling assumptions: equal forward rate for both substrates, `γ`-fold discard rate for the
non-cognate one, independent stages, equal entry flux. -/

/-- Cognate commitment probability `kf / (kf + kd)` of one irreversible checkpoint. -/
noncomputable def stageCommit (kf kd : ℝ) : ℝ := kf / (kf + kd)

/-- Non-cognate commitment probability `kf / (kf + γ kd)` of the same checkpoint. -/
noncomputable def stageCommitWrong (γ kf kd : ℝ) : ℝ := kf / (kf + γ * kd)

/-- Per-stage derivation: the ratio of the non-cognate to the cognate commitment probability is
`(γ - (γ - 1) f)⁻¹`, where `f = kf / (kf + kd)` is the cognate commitment probability. -/
theorem stage_error_ratio {γ kf kd : ℝ} (hγ : 0 < γ) (hkf : 0 < kf) (hkd : 0 ≤ kd) :
    stageCommitWrong γ kf kd / stageCommit kf kd
      = (γ - (γ - 1) * stageCommit kf kd)⁻¹ := by
  unfold stageCommitWrong stageCommit
  have h1 : 0 < kf + kd := by linarith
  have h2 : 0 < kf + γ * kd := by positivity
  have h3 : γ - (γ - 1) * (kf / (kf + kd)) = (kf + γ * kd) / (kf + kd) := by
    field_simp
    ring
  rw [h3, inv_div]
  field_simp

/-- Every stage yield `f ∈ (0, 1]` is realised by some checkpoint rates `kf > 0`, `kd ≥ 0`. -/
theorem stageCommit_surjective {f : ℝ} (hf0 : 0 < f) (hf1 : f ≤ 1) :
    ∃ kf kd : ℝ, 0 < kf ∧ 0 ≤ kd ∧ stageCommit kf kd = f := by
  refine ⟨f, 1 - f, hf0, by linarith, ?_⟩
  unfold stageCommit
  have : f + (1 - f) = 1 := by ring
  rw [this, div_one]

/-- Cascade derivation: for `M` independent irreversible checkpoints with rates `kf j > 0`,
`kd j ≥ 0`, the ratio of the non-cognate to the cognate pass-through probability equals
`cascadeError γ f` with the stage yields `f j = stageCommit (kf j) (kd j)`. -/
theorem cascade_error_derivation {M : ℕ} {γ : ℝ} (hγ : 0 < γ) (kf kd : Fin M → ℝ)
    (hkf : ∀ j, 0 < kf j) (hkd : ∀ j, 0 ≤ kd j) :
    (∏ j, stageCommitWrong γ (kf j) (kd j)) / (∏ j, stageCommit (kf j) (kd j))
      = cascadeError γ (fun j => stageCommit (kf j) (kd j)) := by
  rw [← Finset.prod_div_distrib]
  unfold cascadeError
  exact Finset.prod_congr rfl fun j _ => stage_error_ratio hγ (hkf j) (hkd j)

end Solved.Biophysics.KPR
