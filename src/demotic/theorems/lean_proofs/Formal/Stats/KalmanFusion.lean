import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Kalman Filtering Optimality, Steady-State DARE, Information Fusion, and Delay Inflation

Five exact estimation-theory theorems for linear-Gaussian filtering and multi-sensor fusion:
1. `kalman_gain_opt_var`: Exact posterior variance quadratic excess
   `(1 - K)^2 P + K^2 R = P R / (P + R) + (P + R) (K - K*)^2`, uniquely minimized at `K* = P / (P + R)`,
   with strict variance reduction `P R / (P + R) < min(P, R)`.
2. `dare_steady_state_exact`: Exact closed-form scalar DARE fixed point `P* = (Q + √(Q^2 + 4 Q R)) / 2`
   obeying `P* = P* R / (P* + R) + Q` with posterior variance `0 < P* - Q < R`.
3. `info_form_sensor_fusion`: Exact multi-sensor information-form additivity `J_tot = J₀ + ∑_k J_k`,
   strictly reducing fused variance below every individual sensor variance.
4. `delayed_meas_inflation`: Exact linear prediction-variance inflation `P⁺ + d * Q` across `d`
   unmeasured delay steps, strictly increasing in `d`.
5. `nis_mahalanobis_gate`: Exact relationship `(Δx̂)^2 = (P^2 / (P + R)) * (ν^2 / (P + R))` linking
   Kalman state update magnitude directly to Normalized Innovation Squared (NIS).
-/

namespace Formal.Stats.KalmanFusion

open scoped BigOperators

/-- **Theorem 1 (Kalman Gain Global Variance Optimality & Strict Reduction).**
For prior variance `P > 0`, measurement variance `R > 0`, and any linear gain `K : ℝ`:
at `K* = P / (P + R)`, the posterior variance `V(K) = (1 - K)^2 P + K^2 R` satisfies
`V(K) = P * R / (P + R) + (P + R) * (K - K*)^2`, `V(K*) ≤ V(K)`, `V(K*) < P`, and `V(K*) < R`. -/
theorem kalman_gain_opt_var {P R K : ℝ} (hP : 0 < P) (hR : 0 < R) :
    let Kstar : ℝ := P / (P + R)
    let V : ℝ → ℝ := fun k => (1 - k) ^ 2 * P + k ^ 2 * R
    V K = P * R / (P + R) + (P + R) * (K - Kstar) ^ 2 ∧
      V Kstar = P * R / (P + R) ∧
      V Kstar ≤ V K ∧ V Kstar < P ∧ V Kstar < R := by
  intro Kstar V
  have hPR : 0 < P + R := by linarith
  have hPR_ne : P + R ≠ 0 := ne_of_gt hPR
  have hquad : V K = P * R / (P + R) + (P + R) * (K - Kstar) ^ 2 := by
    dsimp [V, Kstar]
    field_simp [hPR_ne]
    ring
  have hopt : V Kstar = P * R / (P + R) := by
    dsimp [V, Kstar]
    field_simp [hPR_ne]
    ring
  have hltP : V Kstar < P := by
    rw [hopt, div_lt_iff₀ hPR]; nlinarith
  have hltR : V Kstar < R := by
    rw [hopt, div_lt_iff₀ hPR]; nlinarith
  exact ⟨hquad, hopt, by nlinarith [sq_nonneg (K - Kstar)], hltP, hltR⟩

/-- **Theorem 2 (Exact Closed-Form Scalar DARE Steady-State Variance).**
For process noise `Q > 0` and measurement noise `R > 0`, the closed-form steady-state prior
variance `P* = (Q + √(Q^2 + 4 Q R)) / 2` satisfies:
(a) `Q < P*`;
(b) Exact DARE fixed point: `P* = P* * R / (P* + R) + Q`;
(c) Steady-state posterior variance `P⁺ = P* - Q` obeys `0 < P⁺ < R`. -/
theorem dare_steady_state_exact {Q R : ℝ} (hQ : 0 < Q) (hR : 0 < R) :
    let Pstar : ℝ := (Q + Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2
    Q < Pstar ∧
      Pstar = Pstar * R / (Pstar + R) + Q ∧
      0 < Pstar - Q ∧ Pstar - Q < R := by
  intro Pstar
  have hrad : 0 < Q ^ 2 + 4 * Q * R := by positivity
  have hsq : Real.sqrt (Q ^ 2 + 4 * Q * R) ^ 2 = Q ^ 2 + 4 * Q * R :=
    Real.sq_sqrt (le_of_lt hrad)
  have hgtQ : Q < Real.sqrt (Q ^ 2 + 4 * Q * R) :=
    calc Q = Real.sqrt (Q ^ 2) := (Real.sqrt_sq (le_of_lt hQ)).symm
      _ < Real.sqrt (Q ^ 2 + 4 * Q * R) := Real.sqrt_lt_sqrt (sq_nonneg Q) (by nlinarith)
  have hP_gtQ : Q < Pstar := by dsimp [Pstar]; linarith
  have hP_pos : 0 < Pstar := by linarith
  have hPR : 0 < Pstar + R := by linarith
  have hpoly : Pstar ^ 2 - Q * Pstar - Q * R = 0 := by
    dsimp [Pstar]; nlinarith [hsq]
  have hdare : Pstar = Pstar * R / (Pstar + R) + Q := by
    have hmul : Pstar * (Pstar + R) = Pstar * R + Q * (Pstar + R) := by linarith
    field_simp [ne_of_gt hPR]
    linarith
  have hpost_lt : Pstar - Q < R := by
    have heq : Pstar - Q = Pstar * R / (Pstar + R) := by linarith
    rw [heq, div_lt_iff₀ hPR]
    nlinarith
  exact ⟨hP_gtQ, hdare, by linarith, hpost_lt⟩

/-- **Theorem 3 (Multi-Sensor Information-Form Additivity & Strict Dominance).**
For prior variance `P₀ > 0` and `m` independent sensors with variances `R : Fin m → ℝ` (`R k > 0`),
define fused precision `J_tot = 1 / P₀ + ∑ k, 1 / R k` and fused variance `P_tot = 1 / J_tot`.
Then `0 < P_tot`, `P_tot ≤ P₀` (strict when `m > 0`), and `∀ k, P_tot < R k`. -/
theorem info_form_sensor_fusion {m : ℕ} {P₀ : ℝ} (hP₀ : 0 < P₀)
    (R : Fin m → ℝ) (hR : ∀ k : Fin m, 0 < R k) :
    let Jtot : ℝ := 1 / P₀ + ∑ k : Fin m, 1 / R k
    let Ptot : ℝ := 1 / Jtot
    0 < Ptot ∧ Ptot ≤ P₀ ∧ (∀ k : Fin m, Ptot < R k) := by
  intro Jtot Ptot
  have hsum_nn : 0 ≤ ∑ k : Fin m, 1 / R k :=
    Finset.sum_nonneg fun k _ => div_nonneg zero_le_one (le_of_lt (hR k))
  have hJ_pos : 0 < Jtot := by dsimp [Jtot]; linarith [div_pos one_pos hP₀]
  refine ⟨div_pos one_pos hJ_pos, ?_, ?_⟩
  · dsimp [Ptot]
    have h1 : 1 / P₀ ≤ Jtot := by dsimp [Jtot]; linarith
    have h2 := one_div_le_one_div_of_le (div_pos one_pos hP₀) h1
    simpa using h2
  · intro k
    have hsingle : 1 / R k ≤ ∑ j : Fin m, 1 / R j :=
      Finset.single_le_sum (f := fun j => 1 / R j)
        (fun j _ => div_nonneg zero_le_one (le_of_lt (hR j))) (Finset.mem_univ k)
    have hstrict : 1 / R k < Jtot := by dsimp [Jtot]; linarith [div_pos one_pos hP₀]
    dsimp [Ptot]
    have hlt := one_div_lt_one_div_of_lt (div_pos one_pos (hR k)) hstrict
    simpa using hlt

/-- **Theorem 4 (Out-of-Order / Delayed Measurement Linear Variance Inflation).**
For posterior variance `P⁺ ≥ 0`, process noise `Q > 0`, and delay steps `d₁ < d₂`,
predicted variance `P(d) = P⁺ + d * Q` obeys strict inflation `P(d₁) < P(d₂)` and exact gap
`P(d₂) - P(d₁) = (d₂ - d₁) * Q`. -/
theorem delayed_meas_inflation {Pplus Q d₁ d₂ : ℝ} (hQ : 0 < Q) (hd : d₁ < d₂) :
    let Ppred : ℝ → ℝ := fun d => Pplus + d * Q
    Ppred d₁ < Ppred d₂ ∧ Ppred d₂ - Ppred d₁ = (d₂ - d₁) * Q := by
  intro Ppred
  dsimp [Ppred]
  exact ⟨by nlinarith, by ring⟩

/-- **Theorem 5 (Normalized Innovation Squared & Kalman State-Update Identity).**
For prior variance `P > 0`, measurement variance `R > 0`, innovation `ν : ℝ`, innovation variance
`S = P + R`, state update `Δx = (P / S) * ν`, and `NIS = ν^2 / S`:
`(Δx)^2 = (P^2 / S) * NIS` and `0 ≤ NIS`. -/
theorem nis_mahalanobis_gate {P R ν : ℝ} (hP : 0 < P) (hR : 0 < R) :
    let S : ℝ := P + R
    let dx : ℝ := (P / S) * ν
    let nis : ℝ := ν ^ 2 / S
    dx ^ 2 = (P ^ 2 / S) * nis ∧ 0 ≤ nis := by
  intro S dx nis
  have hS : 0 < S := by dsimp [S]; linarith
  refine ⟨?_, by dsimp [nis]; positivity⟩
  dsimp [dx, nis]
  field_simp [ne_of_gt hS]

end Formal.Stats.KalmanFusion
