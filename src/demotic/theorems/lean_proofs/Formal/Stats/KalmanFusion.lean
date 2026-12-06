import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

/-!
# Scalar Kalman filter: Joseph-form gain, Riccati fixed point, information fusion

Textbook results (Kalman 1960; Anderson–Moore 1979; Bucy–Joseph 1968), `known`.
* `kalman_gain_opt_var`, `kalman_gain_unique_and_precision`: Joseph-form variance
  `(1-K)²P + K²R = PR/(P+R) + (P+R)(K-K*)²`, unique minimiser, precision identity.
* `dare_steady_state_exact`: closed-form fixed point; `dare_unique_stabilising_convergent`:
  bounds, uniqueness among positive fixed points, stabilising closed loop, geometric convergence
  of the Riccati iteration from every `P₀ ≥ 0`.
* `info_form_sensor_fusion`, `sequential_update_equals_information_form`: information form and its
  equality with sequential optimal updates.
* `delayed_meas_inflation`: open-loop random-walk variance growth `Q` per step.
* `kalman_update_nis_identity`, `nis_strictly_decreasing_in_R`: NIS identity and monotonicity in `R`.
  (The `χ²₁` law of NIS is not formalized.)
Modelling: the Joseph-form formula is the error variance of `x̂⁺ = x̂ + K(z - x̂)` for independent
errors of variances `P`, `R`; it is taken as the definition of `V`.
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
    0 < Ptot ∧ Ptot ≤ P₀ ∧ (0 < m → Ptot < P₀) ∧ (∀ k : Fin m, Ptot < R k) := by
  intro Jtot Ptot
  have hsum_nn : 0 ≤ ∑ k : Fin m, 1 / R k :=
    Finset.sum_nonneg fun k _ => div_nonneg zero_le_one (le_of_lt (hR k))
  have hJ_pos : 0 < Jtot := by dsimp [Jtot]; linarith [div_pos one_pos hP₀]
  refine ⟨div_pos one_pos hJ_pos, ?_, ?_, ?_⟩
  · dsimp [Ptot]
    have h1 : 1 / P₀ ≤ Jtot := by dsimp [Jtot]; linarith
    have h2 := one_div_le_one_div_of_le (div_pos one_pos hP₀) h1
    simpa using h2
  · intro hm
    dsimp [Ptot]
    have hsum_pos : 0 < ∑ k : Fin m, 1 / R k :=
      Finset.sum_pos (fun k _ => div_pos one_pos (hR k)) ⟨⟨0, hm⟩, Finset.mem_univ _⟩
    have h1 : 1 / P₀ < Jtot := by dsimp [Jtot]; linarith
    have h2 := one_div_lt_one_div_of_lt (div_pos one_pos hP₀) h1
    simpa using h2
  · intro k
    have hsingle : 1 / R k ≤ ∑ j : Fin m, 1 / R j :=
      Finset.single_le_sum (f := fun j => 1 / R j)
        (fun j _ => div_nonneg zero_le_one (le_of_lt (hR j))) (Finset.mem_univ k)
    have hstrict : 1 / R k < Jtot := by dsimp [Jtot]; linarith [div_pos one_pos hP₀]
    dsimp [Ptot]
    have hlt := one_div_lt_one_div_of_lt (div_pos one_pos (hR k)) hstrict
    simpa using hlt

/-- **Theorem 4 (Open-loop variance growth over unmeasured steps).**
For any real `P⁺`, process noise `Q > 0`, and delay steps `d₁ < d₂`,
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
theorem kalman_update_nis_identity {P R ν : ℝ} (hP : 0 < P) (hR : 0 < R) :
    let S : ℝ := P + R
    let dx : ℝ := (P / S) * ν
    let nis : ℝ := ν ^ 2 / S
    dx ^ 2 = (P ^ 2 / S) * nis ∧ 0 ≤ nis := by
  intro S dx nis
  have hS : 0 < S := by dsimp [S]; linarith
  refine ⟨?_, by dsimp [nis]; positivity⟩
  dsimp [dx, nis]
  field_simp [ne_of_gt hS]

/-- **Uniqueness of the optimal gain, and the precision identity.**  `V K = V K*` iff `K = K*`
(so `K*` is the unique minimiser), and `1 / V(K*) = 1/P + 1/R`. -/
theorem kalman_gain_unique_and_precision {P R K : ℝ} (hP : 0 < P) (hR : 0 < R) :
    let V : ℝ → ℝ := fun k => (1 - k) ^ 2 * P + k ^ 2 * R
    (V K ≤ V (P / (P + R)) ↔ K = P / (P + R)) ∧ 1 / V (P / (P + R)) = 1 / P + 1 / R := by
  intro V
  have hPR : 0 < P + R := by linarith
  have hquad : V K = P * R / (P + R) + (P + R) * (K - P / (P + R)) ^ 2 := by
    dsimp [V]; field_simp; ring
  have hopt : V (P / (P + R)) = P * R / (P + R) := by dsimp [V]; field_simp; ring
  refine ⟨?_, ?_⟩
  · rw [hquad, hopt]
    constructor
    · intro h
      have h0 : (P + R) * (K - P / (P + R)) ^ 2 ≤ 0 := by linarith
      have h1 : (K - P / (P + R)) ^ 2 ≤ 0 := by
        by_contra hc; push Not at hc; nlinarith [mul_pos hPR hc]
      exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h1 (sq_nonneg _)))
    · intro h; rw [h]; simp
  · rw [hopt]; field_simp; ring

/-- Scalar Riccati map `f P = P R/(P+R) + Q`. -/
noncomputable def ricc (Q R P : ℝ) : ℝ := P * R / (P + R) + Q

/-- **Scalar DARE: uniqueness, bounds, stabilisation, global convergence** (random-walk model
`x⁺ = x + w`, `z = x + v`; Anderson–Moore 1979, Ch. 4).  For `Q, R > 0`, with
`P* = (Q + √(Q²+4QR))/2`:
(a) `Q < P* < Q + √(QR)`;
(b) every `P > 0` with `P = ricc P` equals `P*`; also `P*` is the larger root of
    `P² - Q P - Q R = 0`, the other root being negative;
(c) the closed loop `1 - K* = R/(P*+R)` lies in `(0,1)`;
(d) with `c = R²/(Q+R)² < 1`, for every `P₀ ≥ 0` and `n`:
    `|ricc^[n+1] P₀ - P*| ≤ c^n |ricc P₀ - P*|`, hence `ricc^[n] P₀ → P*`. -/
theorem dare_unique_stabilising_convergent {Q R : ℝ} (hQ : 0 < Q) (hR : 0 < R) :
    let Ps : ℝ := (Q + Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2
    let c : ℝ := R ^ 2 / (Q + R) ^ 2
    (Q < Ps ∧ Ps < Q + Real.sqrt (Q * R)) ∧
    (∀ P : ℝ, 0 < P → ricc Q R P = P → P = Ps) ∧
    ((Q - Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2 < 0 ∧
      Ps ^ 2 - Q * Ps - Q * R = 0 ∧
      ((Q - Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2) ^ 2 - Q * ((Q - Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2)
        - Q * R = 0) ∧
    (0 < 1 - Ps / (Ps + R) ∧ 1 - Ps / (Ps + R) < 1 ∧ 1 - Ps / (Ps + R) = R / (Ps + R)) ∧
    (0 < c ∧ c < 1) ∧
    (∀ P₀ : ℝ, 0 ≤ P₀ → ∀ n : ℕ,
      |(ricc Q R)^[n + 1] P₀ - Ps| ≤ c ^ n * |ricc Q R P₀ - Ps|) ∧
    (∀ P₀ : ℝ, 0 ≤ P₀ → Filter.Tendsto (fun n : ℕ => (ricc Q R)^[n] P₀) Filter.atTop
      (nhds Ps)) := by
  intro Ps c
  have hrad : 0 < Q ^ 2 + 4 * Q * R := by positivity
  set sq := Real.sqrt (Q ^ 2 + 4 * Q * R) with hsq_def
  have hsq : sq ^ 2 = Q ^ 2 + 4 * Q * R := Real.sq_sqrt hrad.le
  have hsq_pos : 0 < sq := Real.sqrt_pos.mpr hrad
  have hgtQ : Q < sq := by nlinarith
  have hPsQ : Q < Ps := by dsimp [Ps]; linarith
  have hPs_pos : 0 < Ps := by linarith
  have hpoly : Ps ^ 2 - Q * Ps - Q * R = 0 := by dsimp [Ps]; nlinarith [hsq]
  have hfix : ricc Q R Ps = Ps := by
    unfold ricc
    have hPR : Ps + R ≠ 0 := by positivity
    field_simp
    nlinarith [hpoly]
  -- contraction estimate on [Q, ∞)
  have hcpos : 0 < c := by positivity
  have hc1 : c < 1 := by
    dsimp [c]; rw [div_lt_one (by positivity)]; nlinarith
  have hcontr : ∀ a b : ℝ, Q ≤ a → Q ≤ b → |ricc Q R a - ricc Q R b| ≤ c * |a - b| := by
    intro a b ha hb
    have ha' : 0 < a + R := by linarith
    have hb' : 0 < b + R := by linarith
    have e : ricc Q R a - ricc Q R b = R ^ 2 * (a - b) / ((a + R) * (b + R)) := by
      unfold ricc; field_simp; ring
    rw [e, abs_div, abs_mul, abs_of_pos (by positivity : 0 < R ^ 2),
      abs_of_pos (mul_pos ha' hb')]
    dsimp [c]
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
    have h1 : (Q + R) ^ 2 ≤ (a + R) * (b + R) := by nlinarith
    have := abs_nonneg (a - b)
    nlinarith [mul_nonneg (mul_nonneg (sq_nonneg R) this) (sub_nonneg.mpr h1)]
  have hge : ∀ P : ℝ, 0 ≤ P → Q ≤ ricc Q R P := by
    intro P hP; unfold ricc
    have : 0 ≤ P * R / (P + R) := by positivity
    linarith
  have hge_it : ∀ n : ℕ, ∀ P₀ : ℝ, 0 ≤ P₀ → Q ≤ (ricc Q R)^[n + 1] P₀ := by
    intro n P₀ hP₀
    induction n with
    | zero => simpa using hge P₀ hP₀
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      exact hge _ (le_trans hQ.le ih)
  have hconv : ∀ P₀ : ℝ, 0 ≤ P₀ → ∀ n : ℕ,
      |(ricc Q R)^[n + 1] P₀ - Ps| ≤ c ^ n * |ricc Q R P₀ - Ps| := by
    intro P₀ hP₀ n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      have h := hcontr _ Ps (hge_it k P₀ hP₀) hPsQ.le
      rw [hfix] at h
      calc _ ≤ c * |(ricc Q R)^[k + 1] P₀ - Ps| := h
        _ ≤ c * (c ^ k * |ricc Q R P₀ - Ps|) := by gcongr
        _ = c ^ (k + 1) * |ricc Q R P₀ - Ps| := by ring
  refine ⟨⟨hPsQ, ?_⟩, ?_, ⟨?_, hpoly, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨hcpos, hc1⟩, hconv, ?_⟩
  · -- Ps < Q + √(QR)
    have hqr : 0 < Real.sqrt (Q * R) := Real.sqrt_pos.mpr (by positivity)
    have hqr2 : Real.sqrt (Q * R) ^ 2 = Q * R := Real.sq_sqrt (by positivity)
    have : sq < Q + 2 * Real.sqrt (Q * R) := by
      apply lt_of_pow_lt_pow_left₀ 2 (by positivity)
      nlinarith [mul_pos hQ hqr]
    dsimp [Ps]; linarith
  · intro P hP hPfix
    have hPQ : Q ≤ P := by
      have := hge P hP.le; rw [hPfix] at this; exact this
    have h := hcontr P Ps hPQ hPsQ.le
    rw [hPfix, hfix] at h
    by_contra hne
    have hpos : 0 < |P - Ps| := abs_pos.mpr (sub_ne_zero.mpr hne)
    nlinarith
  · linarith
  · nlinarith [hsq]
  · have : 0 < Ps + R := by linarith
    rw [show 1 - Ps / (Ps + R) = R / (Ps + R) by field_simp; ring]; positivity
  · have : 0 < Ps + R := by linarith
    rw [show 1 - Ps / (Ps + R) = R / (Ps + R) by field_simp; ring]
    have : 0 < Ps / (Ps + R) := by positivity
    linarith [show 1 - Ps / (Ps + R) = R / (Ps + R) by field_simp; ring]
  · have : 0 < Ps + R := by linarith
    field_simp; ring
  · intro P₀ hP₀
    have h1 : Filter.Tendsto (fun n : ℕ => c ^ n * |ricc Q R P₀ - Ps|) Filter.atTop (nhds 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hcpos.le hc1).mul_const
        |ricc Q R P₀ - Ps|
    have h2 : Filter.Tendsto (fun n : ℕ => (ricc Q R)^[n + 1] P₀) Filter.atTop (nhds Ps) := by
      rw [tendsto_iff_dist_tendsto_zero]
      exact squeeze_zero (fun n => dist_nonneg) (fun n => by
        rw [Real.dist_eq]; exact hconv P₀ hP₀ n) h1
    exact (Filter.tendsto_add_atTop_iff_nat (f := fun n : ℕ => (ricc Q R)^[n] P₀) 1).mp h2

/-- **Sequential scalar Kalman updates equal the information form.**  Updating the variance
successively with sensors of variances `Rs` (`P ↦ P R/(P+R)`, the optimal-gain posterior variance)
yields `1 / (1/P₀ + ∑ 1/R)`; in particular the result does not depend on the order of the list. -/
theorem sequential_update_equals_information_form (Rs : List ℝ) (hRs : ∀ r ∈ Rs, 0 < r)
    {P₀ : ℝ} (hP : 0 < P₀) :
    Rs.foldl (fun P r => P * r / (P + r)) P₀ = 1 / (1 / P₀ + (Rs.map fun r => 1 / r).sum) := by
  induction Rs generalizing P₀ with
  | nil => simp
  | cons r t ih =>
    have hr : 0 < r := hRs r (by simp)
    have hP' : 0 < P₀ * r / (P₀ + r) := by positivity
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih (fun x hx => hRs x (by simp [hx])) hP']
    congr 1
    field_simp
    ring

/-- **NIS is strictly decreasing in the measurement variance** (for nonzero innovation):
`0 < P`, `0 < R₁ < R₂`, `ν ≠ 0` give `ν²/(P+R₂) < ν²/(P+R₁)`. -/
theorem nis_strictly_decreasing_in_R {P R₁ R₂ ν : ℝ} (hP : 0 < P) (h1 : 0 < R₁) (h12 : R₁ < R₂)
    (hν : ν ≠ 0) : ν ^ 2 / (P + R₂) < ν ^ 2 / (P + R₁) :=
  div_lt_div_of_pos_left (by positivity) (by linarith) (by linarith)

end Formal.Stats.KalmanFusion
