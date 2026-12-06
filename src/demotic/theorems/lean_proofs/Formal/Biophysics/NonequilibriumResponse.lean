import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Field

/-!
# Finite-Perturbation Response Bounds for Rank-1 Tree-Partitioned Steady States and Markov Rings

Formalization of `results/nonequilibrium-nonlinear-response/PROOF.md`.

For any rank-1 kinetic-barrier perturbation `s ↦ c * s` (`c = exp(-ΔB) > 0`) of a nonequilibrium
steady-state observable
`r(s) = (a₀ + a₁ s) / ((a₀ + b₀) + (a₁ + b₁) s)`
whose tree-partitioned weights obey the cross-ratio hypothesis H_F (a bound by the cycle affinity only for the ring, Theorem 6)
`exp(-F) * (a₀ b₁) ≤ a₁ b₀ ≤ exp(F) * (a₀ b₁)` (`F ≥ 0`), let
`u := max (√c) (1 / √c) = exp(|ΔB| / 2) ≥ 1` and `t := exp(F / 2) ≥ 1`. We prove:

1. **Exact finite-perturbation nonlinear odds-ratio ceiling** (symmetric in `|ΔB|` and `F`):
   `r(c s)(1 - r(s)) ≤ ((1 + u t) / (u + t))² * r(s)(1 - r(c s))`.
2. **Strict sub-linear dominance over integrated linear response**:
   for all `Δ > 0` and `F > 0`,
   `2 ln((1 + exp((Δ + F)/2)) / (exp(Δ/2) + exp(F/2))) < Δ * tanh(F / 4)`
   and `< min Δ F`.
3. **Exact two-tanh nonlinear occupancy-shift ceiling & simultaneous attainment**:
   `|r(c s) - r(s)| ≤ tanh(|ΔB| / 4) * tanh(F / 4)`,
   attained simultaneously with the odds-ratio ceiling by explicit positive weights.
4. **Infinitesimal limit of the rank-1 bound** (same form as the Owen–Gingrich–Horowitz 2020 bound,
   proved here only under the rank-1 cross-ratio hypothesis, not for general networks):
   `|s r'(s)| ≤ r(s)(1 - r(s)) * tanh(F / 4) ≤ (1 / 4) * tanh(F / 4)`.
5. **Multi-edge sequential composition law** for `m` perturbed barriers.
6. **Minimum cross-ratio parameter F** for switching `r(s) ≤ θ_off` to `r(c s) ≥ θ_on`:
   `√R_req < u` and `F ≥ 2 ln((u √R_req - 1) / (u - √R_req))`.
7. **Continuous-time Markov `N`-ring theorem (ring only; general networks are not covered)**: explicit Kirchhoff spanning-tree
   weights satisfy exact master-equation stationarity (`∑_j (π_j W_{ji} - π_i W_{ij}) = 0`) and
   obey `exp(-|F|) a₀ b₁ ≤ a₁ b₀ ≤ exp(|F|) a₀ b₁` for every non-trivial state subset `A`.
-/

open scoped BigOperators

namespace Solved.Biophysics.Noneq

/-! ### Part 1: Rank-1 Rational Response and Exact Nonlinear Odds-Ratio Ceiling -/

/-- Rank-1 perturbed steady-state active occupancy `r(s) = (a₀ + a₁ s) / ((a₀ + b₀) + (a₁ + b₁) s)`. -/
noncomputable def rank1Resp (a₀ b₀ a₁ b₁ s : ℝ) : ℝ :=
  (a₀ + a₁ * s) / ((a₀ + b₀) + (a₁ + b₁) * s)

/-- Quotient-rule derivative `r'(s)` of `rank1Resp`. -/
noncomputable def rank1Deriv (a₀ b₀ a₁ b₁ s : ℝ) : ℝ :=
  (a₁ * b₀ - a₀ * b₁) / ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2

/-- **Theorem 1a (Analytic derivative of rank-1 steady-state response)**. -/
theorem rank1Resp_hasDerivAt (a₀ b₀ a₁ b₁ s : ℝ)
    (hden : (a₀ + b₀) + (a₁ + b₁) * s ≠ 0) :
    HasDerivAt (rank1Resp a₀ b₀ a₁ b₁) (rank1Deriv a₀ b₀ a₁ b₁ s) s := by
  unfold rank1Resp rank1Deriv
  have hnum : HasDerivAt (fun x : ℝ => a₀ + a₁ * x) a₁ s := by
    simpa using (hasDerivAt_const s a₀).fun_add ((hasDerivAt_id' s).const_mul a₁)
  have hden' : HasDerivAt (fun x : ℝ => (a₀ + b₀) + (a₁ + b₁) * x) (a₁ + b₁) s := by
    simpa using (hasDerivAt_const s (a₀ + b₀)).fun_add ((hasDerivAt_id' s).const_mul (a₁ + b₁))
  have hq := hnum.fun_div hden' hden
  have heq : (a₁ * ((a₀ + b₀) + (a₁ + b₁) * s) - (a₀ + a₁ * s) * (a₁ + b₁))
      / ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2
      = (a₁ * b₀ - a₀ * b₁) / ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2 := by
    congr 1; ring
  rwa [heq] at hq

/-- Core algebraic AM-GM + perfect-square lemma:
for `a₀, b₀, a₁, b₁ > 0`, `u ≥ 1`, `t ≥ 1` with `a₁ b₀ ≤ t² a₀ b₁`,
`r(u²)(1 - r(1)) ≤ ((1 + u t) / (u + t))² * r(1)(1 - r(u²))`. -/
lemma core_nonlinear_odds_ratio {a₀ b₀ a₁ b₁ u t : ℝ}
    (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) (ha₁ : 0 < a₁) (hb₁ : 0 < b₁)
    (hu : 1 ≤ u) (ht : 1 ≤ t) (haff : a₁ * b₀ ≤ t ^ 2 * (a₀ * b₁)) :
    rank1Resp a₀ b₀ a₁ b₁ (u ^ 2) * (1 - rank1Resp a₀ b₀ a₁ b₁ 1)
      ≤ ((1 + u * t) / (u + t)) ^ 2
        * (rank1Resp a₀ b₀ a₁ b₁ 1 * (1 - rank1Resp a₀ b₀ a₁ b₁ (u ^ 2))) := by
  have hd1 : 0 < (a₀ + b₀) + (a₁ + b₁) * 1 := by linarith
  have hd2 : 0 < (a₀ + b₀) + (a₁ + b₁) * u ^ 2 := by nlinarith
  have hut : 0 < u + t := by linarith
  have h1ut : 0 < 1 + u * t := by nlinarith
  have hab : 0 < a₀ * b₁ := mul_pos ha₀ hb₁
  -- Clear denominators (a₀ + b₀ + a₁ + b₁) and (a₀ + b₀ + (a₁ + b₁) u²)
  have hnum_lhs : ((a₀ + b₀) + (a₁ + b₁) * 1) * ((a₀ + b₀) + (a₁ + b₁) * u ^ 2)
      * (rank1Resp a₀ b₀ a₁ b₁ (u ^ 2) * (1 - rank1Resp a₀ b₀ a₁ b₁ 1))
      = (a₀ + a₁ * u ^ 2) * (b₀ + b₁) := by
    unfold rank1Resp
    field_simp [ne_of_gt hd1, ne_of_gt hd2]
    ring
  have hnum_rhs : ((a₀ + b₀) + (a₁ + b₁) * 1) * ((a₀ + b₀) + (a₁ + b₁) * u ^ 2)
      * (rank1Resp a₀ b₀ a₁ b₁ 1 * (1 - rank1Resp a₀ b₀ a₁ b₁ (u ^ 2)))
      = (a₀ + a₁) * (b₀ + b₁ * u ^ 2) := by
    unfold rank1Resp
    field_simp [ne_of_gt hd1, ne_of_gt hd2]
    ring
  suffices hmain :
      (u + t) ^ 2 * ((a₀ + a₁ * u ^ 2) * (b₀ + b₁))
        ≤ (1 + u * t) ^ 2 * ((a₀ + a₁) * (b₀ + b₁ * u ^ 2)) by
    have hdiv : (a₀ + a₁ * u ^ 2) * (b₀ + b₁)
        ≤ ((1 + u * t) / (u + t)) ^ 2 * ((a₀ + a₁) * (b₀ + b₁ * u ^ 2)) := by
      rw [div_pow, div_mul_eq_mul_div, le_div_iff₀ (pow_pos hut 2)]
      linarith
    have hmul : ((a₀ + b₀) + (a₁ + b₁) * 1) * ((a₀ + b₀) + (a₁ + b₁) * u ^ 2)
        * (rank1Resp a₀ b₀ a₁ b₁ (u ^ 2) * (1 - rank1Resp a₀ b₀ a₁ b₁ 1))
        ≤ ((a₀ + b₀) + (a₁ + b₁) * 1) * ((a₀ + b₀) + (a₁ + b₁) * u ^ 2)
        * (((1 + u * t) / (u + t)) ^ 2
          * (rank1Resp a₀ b₀ a₁ b₁ 1 * (1 - rank1Resp a₀ b₀ a₁ b₁ (u ^ 2)))) := by
      rw [hnum_lhs]
      have hre : ((a₀ + b₀) + (a₁ + b₁) * 1) * ((a₀ + b₀) + (a₁ + b₁) * u ^ 2)
          * (((1 + u * t) / (u + t)) ^ 2
            * (rank1Resp a₀ b₀ a₁ b₁ 1 * (1 - rank1Resp a₀ b₀ a₁ b₁ (u ^ 2))))
          = ((1 + u * t) / (u + t)) ^ 2 * ((a₀ + a₁) * (b₀ + b₁ * u ^ 2)) := by
        rw [← hnum_rhs]; ring
      rw [hre]; exact hdiv
    exact le_of_mul_le_mul_left hmul (mul_pos hd1 hd2)
  -- Normalize by a₀ * b₁ > 0: x = b₀ / b₁, y = a₁ / a₀, K = x * y ≤ t², z = x + u² y ≥ 2 u √K
  set x := b₀ / b₁
  set y := a₁ / a₀
  have hx : 0 < x := div_pos hb₀ hb₁
  have hy : 0 < y := div_pos ha₁ ha₀
  set K := x * y
  have hK_pos : 0 < K := mul_pos hx hy
  have hK_le : K ≤ t ^ 2 := by
    have hxy : K = (a₁ * b₀) / (a₀ * b₁) := by dsimp only [K, x, y]; field_simp [ne_of_gt ha₀, ne_of_gt hb₁]
    rw [hxy, div_le_iff₀ hab]
    exact haff
  have hl_norm : (a₀ + a₁ * u ^ 2) * (b₀ + b₁) = (a₀ * b₁) * (1 + u ^ 2 * K + (x + u ^ 2 * y)) := by
    dsimp only [K, x, y]; field_simp [ne_of_gt ha₀, ne_of_gt hb₁]; ring
  have hr_norm : (a₀ + a₁) * (b₀ + b₁ * u ^ 2) = (a₀ * b₁) * (u ^ 2 + K + (x + u ^ 2 * y)) := by
    dsimp only [K, x, y]; field_simp [ne_of_gt ha₀, ne_of_gt hb₁]; ring
  rw [hl_norm, hr_norm]
  suffices hred : (u + t) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y))
      ≤ (1 + u * t) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y)) by
    have := mul_le_mul_of_nonneg_left hred (le_of_lt hab)
    linarith
  rcases le_or_gt K 1 with hK1 | hK1
  · -- When K ≤ 1: 1 + u² K ≤ u² + K, and (u + t)² ≤ (1 + u t)²
    have h1 : 1 + u ^ 2 * K ≤ u ^ 2 + K := by
      have : (u ^ 2 - 1) * (1 - K) ≥ 0 := mul_nonneg (by nlinarith) (by linarith)
      linarith
    have h2 : (u + t) ^ 2 ≤ (1 + u * t) ^ 2 := by
      have hlin : u + t ≤ 1 + u * t := by nlinarith
      exact pow_le_pow_left₀ (by linarith) hlin 2
    have hpos_l : 0 ≤ 1 + u ^ 2 * K + (x + u ^ 2 * y) := by positivity
    exact mul_le_mul h2 (by linarith) hpos_l (sq_nonneg _)
  · -- When K > 1: use AM-GM z = x + u² y ≥ 2 u √K and monotonicity in √K ≤ t
    set sK := Real.sqrt K
    have hsK_sq : sK ^ 2 = K := Real.sq_sqrt (le_of_lt hK_pos)
    have hsK_le : sK ≤ t := by
      rw [Real.sqrt_le_left (by linarith)]
      exact hK_le
    have hsK_ge1 : 1 ≤ sK := by
      rw [Real.le_sqrt zero_le_one (le_of_lt hK_pos)]
      linarith
    have hamgm : 2 * u * sK ≤ x + u ^ 2 * y := by
      have hsq : 0 ≤ (Real.sqrt x - u * Real.sqrt y) ^ 2 := sq_nonneg _
      have hprod : Real.sqrt x * Real.sqrt y = sK := by
        dsimp only [sK, K]; exact (Real.sqrt_mul (le_of_lt hx) y).symm
      have hx2 : Real.sqrt x ^ 2 = x := Real.sq_sqrt (le_of_lt hx)
      have hy2 : Real.sqrt y ^ 2 = y := Real.sq_sqrt (le_of_lt hy)
      have hexp : (Real.sqrt x - u * Real.sqrt y) ^ 2
          = Real.sqrt x ^ 2 - 2 * u * (Real.sqrt x * Real.sqrt y) + u ^ 2 * Real.sqrt y ^ 2 := by ring
      rw [hx2, hy2, hprod] at hexp
      linarith
    have hstep1 : (u + sK) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y))
        ≤ (1 + u * sK) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y)) := by
      have hident :
          (1 + u * sK) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y))
            - (u + sK) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y))
          = (u ^ 2 - 1) * (K - 1) * ((x + u ^ 2 * y) - 2 * u * sK) := by
        rw [← hsK_sq]; ring
      have hu2 : 0 ≤ u ^ 2 - 1 := by nlinarith
      have hKm1 : 0 ≤ K - 1 := by linarith
      have hnn : 0 ≤ (u ^ 2 - 1) * (K - 1) * ((x + u ^ 2 * y) - 2 * u * sK) :=
        mul_nonneg (mul_nonneg hu2 hKm1) (by linarith)
      linarith
    have hstep2 : (1 + u * sK) * (u + t) ≤ (1 + u * t) * (u + sK) := by
      have hdiff : (1 + u * t) * (u + sK) - (1 + u * sK) * (u + t) = (u ^ 2 - 1) * (t - sK) := by ring
      have hnn : 0 ≤ (u ^ 2 - 1) * (t - sK) :=
        mul_nonneg (sub_nonneg.mpr (one_le_pow₀ hu)) (sub_nonneg.mpr hsK_le)
      linarith
    have hstep2_sq : (1 + u * sK) ^ 2 * (u + t) ^ 2 ≤ (1 + u * t) ^ 2 * (u + sK) ^ 2 := by
      have h1 : 0 ≤ (1 + u * sK) * (u + t) :=
        mul_nonneg (add_nonneg zero_le_one (mul_nonneg (le_trans zero_le_one hu) (le_trans zero_le_one hsK_ge1)))
          (add_nonneg (le_trans zero_le_one hu) (le_trans zero_le_one ht))
      have h2 := pow_le_pow_left₀ h1 hstep2 2
      have heq1 : ((1 + u * sK) * (u + t)) ^ 2 = (1 + u * sK) ^ 2 * (u + t) ^ 2 := by ring
      have heq2 : ((1 + u * t) * (u + sK)) ^ 2 = (1 + u * t) ^ 2 * (u + sK) ^ 2 := by ring
      rwa [heq1, heq2] at h2
    have hpos_usK : 0 < (u + sK) ^ 2 :=
      sq_pos_of_pos (add_pos (lt_of_lt_of_le zero_lt_one hu) (lt_of_lt_of_le zero_lt_one hsK_ge1))
    have hpos_rhs : 0 < u ^ 2 + K + (x + u ^ 2 * y) :=
      add_pos
        (add_pos (sq_pos_of_pos (lt_of_lt_of_le zero_lt_one hu)) hK_pos)
        (add_pos hx (mul_pos (sq_pos_of_pos (lt_of_lt_of_le zero_lt_one hu)) hy))
    have hcomb : (u + sK) ^ 2 * ((u + t) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y)))
        ≤ (u + sK) ^ 2 * ((1 + u * t) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y))) := by
      calc
        (u + sK) ^ 2 * ((u + t) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y)))
            = (u + t) ^ 2 * ((u + sK) ^ 2 * (1 + u ^ 2 * K + (x + u ^ 2 * y))) := by ring
        _ ≤ (u + t) ^ 2 * ((1 + u * sK) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y))) :=
            mul_le_mul_of_nonneg_left hstep1 (sq_nonneg _)
        _ = ((1 + u * sK) ^ 2 * (u + t) ^ 2) * (u ^ 2 + K + (x + u ^ 2 * y)) := by ring
        _ ≤ ((1 + u * t) ^ 2 * (u + sK) ^ 2) * (u ^ 2 + K + (x + u ^ 2 * y)) :=
            mul_le_mul_of_nonneg_right hstep2_sq (le_of_lt hpos_rhs)
        _ = (u + sK) ^ 2 * ((1 + u * t) ^ 2 * (u ^ 2 + K + (x + u ^ 2 * y))) := by ring
    exact le_of_mul_le_mul_left hcomb hpos_usK

/-- **Theorem 1b (Exact finite-perturbation nonlinear odds-ratio ceiling)**:
For any positive tree-partitioned weights `(a₀, b₀, a₁, b₁)` satisfying the two-sided
cross-ratio hypothesis H_F `exp(-F) a₀ b₁ ≤ a₁ b₀ ≤ exp(F) a₀ b₁` (`F ≥ 0`),
any baseline `s > 0`, and any finite perturbation factor `c > 0`, with
`u = max (√c) (1 / √c)` and `t = exp(F / 2)`:
`r(c s)(1 - r(s)) ≤ ((1 + u t) / (u + t))² * r(s)(1 - r(c s))`. -/
theorem nonlinear_odds_ratio_bound {a₀ b₀ a₁ b₁ s c F : ℝ}
    (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) (ha₁ : 0 < a₁) (hb₁ : 0 < b₁)
    (hs : 0 < s) (hc : 0 < c) (hF : 0 ≤ F)
    (haff_lo : Real.exp (-F) * (a₀ * b₁) ≤ a₁ * b₀)
    (haff_hi : a₁ * b₀ ≤ Real.exp F * (a₀ * b₁)) :
    let u := max (Real.sqrt c) (1 / Real.sqrt c)
    let t := Real.exp (F / 2)
    rank1Resp a₀ b₀ a₁ b₁ (c * s) * (1 - rank1Resp a₀ b₀ a₁ b₁ s)
      ≤ ((1 + u * t) / (u + t)) ^ 2
        * (rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ (c * s))) := by
  intro u t
  have ht : 1 ≤ t := Real.one_le_exp (by linarith)
  have ht2 : t ^ 2 = Real.exp F := by
    dsimp only [t]; rw [sq, ← Real.exp_add]; congr 1; ring
  have hsqrt_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have hreparam : ∀ z : ℝ, rank1Resp a₀ b₀ a₁ b₁ (z * s) = rank1Resp a₀ b₀ (a₁ * s) (b₁ * s) z := by
    intro z; unfold rank1Resp; ring_nf
  have hr_s : rank1Resp a₀ b₀ a₁ b₁ s = rank1Resp a₀ b₀ (a₁ * s) (b₁ * s) 1 := by
    simpa using hreparam 1
  rw [hreparam c, hr_s]
  set a₁' := a₁ * s
  set b₁' := b₁ * s
  have ha₁' : 0 < a₁' := mul_pos ha₁ hs
  have hb₁' : 0 < b₁' := mul_pos hb₁ hs
  rcases le_total 1 c with hc1 | hc1
  · -- c ≥ 1: u = √c, c = u²
    have hu_eq : u = Real.sqrt c := by
      dsimp only [u]
      have hge1 : 1 ≤ Real.sqrt c := by rw [Real.le_sqrt zero_le_one (le_of_lt hc)]; simpa using hc1
      have hle1 : 1 / Real.sqrt c ≤ 1 := (div_le_one hsqrt_pos).mpr hge1
      exact max_eq_left (le_trans hle1 hge1)
    have hu : 1 ≤ u := by rw [hu_eq, Real.le_sqrt zero_le_one (le_of_lt hc)]; simpa using hc1
    have hc_eq : c = u ^ 2 := by rw [hu_eq, Real.sq_sqrt (le_of_lt hc)]
    have haff' : a₁' * b₀ ≤ t ^ 2 * (a₀ * b₁') := by
      rw [ht2]
      have := mul_le_mul_of_nonneg_right haff_hi (le_of_lt hs)
      dsimp only [a₁', b₁']; linarith
    rw [hc_eq]
    exact core_nonlinear_odds_ratio ha₀ hb₀ ha₁' hb₁' hu ht haff'
  · -- 0 < c ≤ 1: swap roles of 0 and 1! u = 1 / √c ≥ 1, 1/c = u²
    have hsqrt_le1 : Real.sqrt c ≤ 1 := by
      rw [Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 1)]; simpa using hc1
    have hu_eq : u = 1 / Real.sqrt c := by
      dsimp only [u]
      have hge1 : 1 ≤ 1 / Real.sqrt c := (one_le_div hsqrt_pos).mpr hsqrt_le1
      exact max_eq_right (le_trans hsqrt_le1 hge1)
    have hu : 1 ≤ u := by
      rw [hu_eq]; exact (one_le_div hsqrt_pos).mpr hsqrt_le1
    have hinv_c : c⁻¹ = u ^ 2 := by
      rw [hu_eq, div_pow, one_pow, Real.sq_sqrt (le_of_lt hc), one_div]
    -- Notice rank1Resp a₀ b₀ a₁' b₁' c = rank1Resp a₁' b₁' a₀ b₀ (1 / c) and
    -- rank1Resp a₀ b₀ a₁' b₁' 1 = rank1Resp a₁' b₁' a₀ b₀ 1!
    have hswap1 : rank1Resp a₀ b₀ a₁' b₁' 1 = rank1Resp a₁' b₁' a₀ b₀ 1 := by
      unfold rank1Resp; ring_nf
    have hswapc : rank1Resp a₀ b₀ a₁' b₁' c = rank1Resp a₁' b₁' a₀ b₀ (u ^ 2) := by
      unfold rank1Resp
      rw [← hinv_c]
      have hcne : c ≠ 0 := ne_of_gt hc
      have hd_ne : (a₀ + b₀) + (a₁' + b₁') * c ≠ 0 := by positivity
      have hd_ne2 : (a₁' + b₁') + (a₀ + b₀) * c⁻¹ ≠ 0 := by positivity
      field_simp [hcne, hd_ne, hd_ne2]
      ring
    have haff_swap : a₀ * b₁' ≤ t ^ 2 * (a₁' * b₀) := by
      rw [ht2]
      have hmul := mul_le_mul_of_nonneg_left haff_lo (le_of_lt (Real.exp_pos F))
      have hcancel : Real.exp F * (Real.exp (-F) * (a₀ * b₁)) = a₀ * b₁ := by
        rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
      rw [hcancel] at hmul
      have hmul_s := mul_le_mul_of_nonneg_right hmul (le_of_lt hs)
      dsimp only [a₁', b₁']; linarith
    rw [hswap1, hswapc]
    exact core_nonlinear_odds_ratio ha₁' hb₁' ha₀ hb₀ hu ht haff_swap

/-! ### Part 2: Strict Sub-Linear Dominance, Two-Tanh Occupancy Shift, and Attainment -/

/-- **Theorem 2a (Strict sub-linear dominance over integrated linear response)**:
For all `Δ > 0` and `F > 0`, the exact nonlinear log-odds ceiling
`2 ln((1 + exp((Δ + F)/2)) / (exp(Δ/2) + exp(F/2)))`
is strictly smaller than both the integrated Owen–Gingrich–Horowitz bound `Δ * tanh(F / 4)`
and `min Δ F`. -/
theorem nonlinear_tighter_than_linear {Δ F : ℝ} (hΔ : 0 < Δ) (hF : 0 < F) :
    let bound := 2 * Real.log ((1 + Real.exp ((Δ + F) / 2)) / (Real.exp (Δ / 2) + Real.exp (F / 2)))
    bound < Δ * Real.tanh (F / 4) ∧ bound < Δ ∧ bound < F := by
  intro bound
  set g : ℝ → ℝ := fun x =>
    2 * Real.log ((1 + Real.exp ((x + F) / 2)) / (Real.exp (x / 2) + Real.exp (F / 2)))
  have hnum_pos : ∀ x : ℝ, 0 < 1 + Real.exp ((x + F) / 2) := fun x => by positivity
  have hden_pos : ∀ x : ℝ, 0 < Real.exp (x / 2) + Real.exp (F / 2) := fun x => by positivity
  -- g(x) = 2 ln(1 + exp((x+F)/2)) - 2 ln(exp(x/2) + exp(F/2))
  have hg_eq : ∀ x : ℝ, g x = 2 * Real.log (1 + Real.exp ((x + F) / 2))
      - 2 * Real.log (Real.exp (x / 2) + Real.exp (F / 2)) := fun x => by
    dsimp only [g]
    rw [Real.log_div (ne_of_gt (hnum_pos x)) (ne_of_gt (hden_pos x))]
    ring
  have hg_deriv : ∀ x : ℝ, HasDerivAt g
      (Real.exp ((x + F) / 2) / (1 + Real.exp ((x + F) / 2))
        - Real.exp (x / 2) / (Real.exp (x / 2) + Real.exp (F / 2))) x := by
    intro x
    have h1 : HasDerivAt (fun z : ℝ => 1 + Real.exp ((z + F) / 2))
        (Real.exp ((x + F) / 2) * (1 / 2)) x := by
      have ha : HasDerivAt (fun z : ℝ => (z + F) / 2) (1 / 2) x := by
        simpa using ((hasDerivAt_id x).add_const F).div_const 2
      simpa using (ha.exp).const_add 1
    have h2 : HasDerivAt (fun z : ℝ => Real.exp (z / 2) + Real.exp (F / 2))
        (Real.exp (x / 2) * (1 / 2)) x := by
      have hb : HasDerivAt (fun z : ℝ => z / 2) (1 / 2) x := by
        simpa using (hasDerivAt_id x).div_const 2
      simpa using (hb.exp).add_const (Real.exp (F / 2))
    have hlog1 := (h1.log (ne_of_gt (hnum_pos x))).const_mul 2
    have hlog2 := (h2.log (ne_of_gt (hden_pos x))).const_mul 2
    convert hlog1.sub hlog2 using 1
    · funext z; exact hg_eq z
    · ring
  have htanh_eq : Real.tanh (F / 4) = (Real.exp (F / 2) - 1) / (Real.exp (F / 2) + 1) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have h1 : Real.exp (F / 2) = Real.exp (F / 4) * Real.exp (F / 4) := by
      rw [← Real.exp_add]; congr 1; ring
    have h2 : Real.exp (-(F / 4)) = (Real.exp (F / 4))⁻¹ := Real.exp_neg (F / 4)
    have hp : Real.exp (F / 4) ≠ 0 := ne_of_gt (Real.exp_pos _)
    have hp2 : Real.exp (F / 4) * Real.exp (F / 4) + 1 ≠ 0 := by positivity
    have hp3 : (Real.exp (F / 4) + (Real.exp (F / 4))⁻¹) / 2 ≠ 0 := by positivity
    rw [h1, h2]
    field_simp [hp, hp2, hp3]
  -- Strictly tighter than Δ * tanh(F/4): show g'(x) < tanh(F/4) for all x > 0 via MVT on [0, Δ]!
  have hstrict_lin : g Δ < Δ * Real.tanh (F / 4) := by
    set h : ℝ → ℝ := fun x => x * Real.tanh (F / 4) - g x
    have hh_deriv : ∀ x : ℝ, HasDerivAt h
        (Real.tanh (F / 4) - (Real.exp ((x + F) / 2) / (1 + Real.exp ((x + F) / 2))
          - Real.exp (x / 2) / (Real.exp (x / 2) + Real.exp (F / 2)))) x := fun x => by
      have hlin : HasDerivAt (fun z : ℝ => z * Real.tanh (F / 4)) (Real.tanh (F / 4)) x := by
        simpa using (hasDerivAt_id x).mul_const (Real.tanh (F / 4))
      exact hlin.sub (hg_deriv x)
    have hcont : ContinuousOn h (Set.Icc 0 Δ) := fun x _ => (hh_deriv x).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ h (Set.Ioo 0 Δ) := fun x _ => (hh_deriv x).differentiableAt.differentiableWithinAt
    obtain ⟨c, hc_mem, hc_eq⟩ := exists_deriv_eq_slope h hΔ hcont hdiff
    have hc_pos : 0 < c := hc_mem.1
    have hd_val : deriv h c = Real.tanh (F / 4)
        - (Real.exp ((c + F) / 2) / (1 + Real.exp ((c + F) / 2))
          - Real.exp (c / 2) / (Real.exp (c / 2) + Real.exp (F / 2))) := (hh_deriv c).deriv
    have hd_pos : 0 < deriv h c := by
      rw [hd_val, htanh_eq]
      set ec := Real.exp (c / 2)
      set eF := Real.exp (F / 2)
      have hec1 : 1 < ec := Real.one_lt_exp_iff.mpr (by linarith)
      have heF1 : 1 < eF := Real.one_lt_exp_iff.mpr (by linarith)
      have hprod_exp : Real.exp ((c + F) / 2) = ec * eF := by
        dsimp only [ec, eF]; rw [← Real.exp_add]; congr 1; ring
      rw [hprod_exp]
      have hden1 : 0 < eF + 1 := by linarith
      have hden2 : 0 < 1 + ec * eF := by positivity
      have hden3 : 0 < ec + eF := by positivity
      have hsub_pos :
          (eF - 1) / (eF + 1) - (ec * eF / (1 + ec * eF) - ec / (ec + eF))
            = (eF - 1) * eF * (ec - 1) ^ 2 / ((eF + 1) * (1 + ec * eF) * (ec + eF)) := by
        field_simp [ne_of_gt hden1, ne_of_gt hden2, ne_of_gt hden3]
        ring
      rw [hsub_pos]
      exact div_pos (mul_pos (mul_pos (by linarith) (by linarith)) (sq_pos_of_pos (by linarith)))
        (mul_pos (mul_pos hden1 hden2) hden3)
    have hh0 : h 0 = 0 := by
      dsimp only [h, g]; simp
    rw [hh0, sub_zero, sub_zero] at hc_eq
    have hpos_hΔ : 0 < h Δ := by
      have : 0 < h Δ / Δ := by linarith
      exact (div_pos_iff_of_pos_right hΔ).mp this
    dsimp only [h] at hpos_hΔ
    linarith
  -- Strictly less than Δ and strictly less than F
  have hlt_Δ : bound < Δ := by
    have ht1 : Real.tanh (F / 4) < 1 := by
      rw [htanh_eq, div_lt_one (by positivity)]; linarith
    have : Δ * Real.tanh (F / 4) < Δ * 1 := mul_lt_mul_of_pos_left ht1 hΔ
    linarith
  have hlt_F : bound < F := by
    set u := Real.exp (Δ / 2)
    set t := Real.exp (F / 2)
    have hu1 : 1 < u := Real.one_lt_exp_iff.mpr (by linarith)
    have ht1 : 1 < t := Real.one_lt_exp_iff.mpr (by linarith)
    have hprod : Real.exp ((Δ + F) / 2) = u * t := by
      dsimp only [u, t]; rw [← Real.exp_add]; congr 1; ring
    have hfrac_lt : (1 + u * t) / (u + t) < t := by
      rw [div_lt_iff₀ (by linarith : 0 < u + t)]
      nlinarith
    have hlog_lt : Real.log ((1 + u * t) / (u + t)) < F / 2 := by
      calc
        Real.log ((1 + u * t) / (u + t)) < Real.log t :=
          Real.log_lt_log (by positivity) hfrac_lt
        _ = F / 2 := Real.log_exp _
    dsimp only [bound]
    rw [hprod]
    linarith
  exact ⟨hstrict_lin, hlt_Δ, hlt_F⟩

/-- Algebraic helper from odds ratio to occupancy shift (via `(1 - (K + 1)a)² ≥ 0`). -/
lemma diff_le_of_sq_odds {a b K : ℝ} (ha0 : 0 ≤ a) (hK : 1 ≤ K)
    (hodds : b * (1 - a) ≤ K ^ 2 * (a * (1 - b))) :
    b - a ≤ (K - 1) / (K + 1) := by
  have hK1 : 0 < K + 1 := by linarith
  have hden : 0 < 1 + (K ^ 2 - 1) * a := by
    have : 0 ≤ (K ^ 2 - 1) * a := mul_nonneg (by nlinarith) ha0
    linarith
  have hba : (b - a) * (1 + (K ^ 2 - 1) * a) ≤ (K ^ 2 - 1) * a * (1 - a) := by nlinarith
  have hident : (K - 1) * (1 + (K ^ 2 - 1) * a) - (K + 1) * ((K ^ 2 - 1) * a * (1 - a))
      = (K - 1) * (1 - (K + 1) * a) ^ 2 := by ring
  have hprod : (K + 1) * ((b - a) * (1 + (K ^ 2 - 1) * a))
      ≤ (K - 1) * (1 + (K ^ 2 - 1) * a) := by nlinarith [sq_nonneg (1 - (K + 1) * a)]
  have hba_K : (K + 1) * (b - a) ≤ K - 1 := by
    have : (1 + (K ^ 2 - 1) * a) * ((K + 1) * (b - a)) ≤ (1 + (K ^ 2 - 1) * a) * (K - 1) := by
      linarith
    exact le_of_mul_le_mul_left this hden
  rw [le_div_iff₀ hK1]
  linarith

/-- Exact hyperbolic tangent representation of `(exp(z/2) - 1) / (exp(z/2) + 1) = tanh(z / 4)`. -/
lemma exp_ratio_eq_tanh (z : ℝ) :
    (Real.exp (z / 2) - 1) / (Real.exp (z / 2) + 1) = Real.tanh (z / 4) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have h1 : Real.exp (z / 2) = Real.exp (z / 4) * Real.exp (z / 4) := by
    rw [← Real.exp_add]; congr 1; ring
  have h2 : Real.exp (-(z / 4)) = (Real.exp (z / 4))⁻¹ := Real.exp_neg (z / 4)
  have hp : Real.exp (z / 4) ≠ 0 := ne_of_gt (Real.exp_pos _)
  have hp2 : Real.exp (z / 4) * Real.exp (z / 4) + 1 ≠ 0 := by positivity
  have hp3 : (Real.exp (z / 4) + (Real.exp (z / 4))⁻¹) / 2 ≠ 0 := by positivity
  rw [h1, h2]
  field_simp [hp, hp2, hp3]

/-- **Theorem 2b (Exact two-tanh nonlinear occupancy-shift ceiling)**:
For any positive weights `(a₀, b₀, a₁, b₁)` obeying `exp(-F) a₀ b₁ ≤ a₁ b₀ ≤ exp(F) a₀ b₁`,
any baseline `s > 0`, and any finite perturbation factor `c > 0`,
`|r(c s) - r(s)| ≤ tanh(|ln c| / 4) * tanh(F / 4)`. -/
theorem nonlinear_occupancy_shift {a₀ b₀ a₁ b₁ s c F : ℝ}
    (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) (ha₁ : 0 < a₁) (hb₁ : 0 < b₁)
    (hs : 0 < s) (hc : 0 < c) (hF : 0 ≤ F)
    (haff_lo : Real.exp (-F) * (a₀ * b₁) ≤ a₁ * b₀)
    (haff_hi : a₁ * b₀ ≤ Real.exp F * (a₀ * b₁)) :
    |rank1Resp a₀ b₀ a₁ b₁ (c * s) - rank1Resp a₀ b₀ a₁ b₁ s|
      ≤ Real.tanh (|Real.log c| / 4) * Real.tanh (F / 4) := by
  set u := max (Real.sqrt c) (1 / Real.sqrt c)
  set t := Real.exp (F / 2)
  have hsqrt_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have hu_eq_exp : u = Real.exp (|Real.log c| / 2) := by
    dsimp only [u]
    rcases le_total 1 c with hc1 | hc1
    · have hge1 : 1 ≤ Real.sqrt c := by rw [Real.le_sqrt zero_le_one (le_of_lt hc)]; simpa using hc1
      have hle1 : 1 / Real.sqrt c ≤ 1 := (div_le_one hsqrt_pos).mpr hge1
      rw [max_eq_left (le_trans hle1 hge1), abs_of_nonneg (Real.log_nonneg hc1)]
      rw [Real.sqrt_eq_iff_eq_sq (le_of_lt hc) (le_of_lt (Real.exp_pos _)), sq, ← Real.exp_add,
        show Real.log c / 2 + Real.log c / 2 = Real.log c by ring, Real.exp_log hc]
    · have hle1 : Real.sqrt c ≤ 1 := by
        rw [Real.sqrt_le_left (by norm_num : (0 : ℝ) ≤ 1)]; simpa using hc1
      have hge1 : 1 ≤ 1 / Real.sqrt c := (one_le_div hsqrt_pos).mpr hle1
      rw [max_eq_right (le_trans hle1 hge1), abs_of_nonpos (Real.log_nonpos (le_of_lt hc) hc1)]
      have hsq : (1 / Real.sqrt c) ^ 2 = c⁻¹ := by
        rw [div_pow, one_pow, Real.sq_sqrt (le_of_lt hc), one_div]
      have hexp_sq : Real.exp (-Real.log c / 2) ^ 2 = c⁻¹ := by
        rw [sq, ← Real.exp_add, show -Real.log c / 2 + -Real.log c / 2 = -Real.log c by ring,
          Real.exp_neg, Real.exp_log hc]
      have h1 : 0 ≤ 1 / Real.sqrt c := le_of_lt (div_pos zero_lt_one hsqrt_pos)
      have h2 : 0 ≤ Real.exp (-Real.log c / 2) := le_of_lt (Real.exp_pos _)
      nlinarith
  have hu1 : 1 ≤ u := by rw [hu_eq_exp]; exact Real.one_le_exp (by positivity)
  have ht1 : 1 ≤ t := Real.one_le_exp (by linarith)
  set K := (1 + u * t) / (u + t)
  have hK1 : 1 ≤ K := by
    dsimp only [K]
    rw [one_le_div (by linarith : 0 < u + t)]
    nlinarith
  have hK_tanh : (K - 1) / (K + 1) = Real.tanh (|Real.log c| / 4) * Real.tanh (F / 4) := by
    have halg : (K - 1) / (K + 1) = ((u - 1) / (u + 1)) * ((t - 1) / (t + 1)) := by
      dsimp only [K]
      have h1 : u + t ≠ 0 := by linarith
      have h2 : u + 1 ≠ 0 := by linarith
      have h3 : t + 1 ≠ 0 := by linarith
      have h4 : (1 + u * t) / (u + t) + 1 ≠ 0 := by positivity
      field_simp [h1, h2, h3, h4]
      ring
    rw [halg, hu_eq_exp, exp_ratio_eq_tanh, exp_ratio_eq_tanh]
  have hfwd := nonlinear_odds_ratio_bound ha₀ hb₀ ha₁ hb₁ hs hc hF haff_lo haff_hi
  have hbwd := nonlinear_odds_ratio_bound ha₀ hb₀ ha₁ hb₁ (mul_pos hc hs) (inv_pos.mpr hc) hF
    haff_lo haff_hi
  have hcs_cancel : c⁻¹ * (c * s) = s := by field_simp [ne_of_gt hc]
  have hu_inv : max (Real.sqrt c⁻¹) (1 / Real.sqrt c⁻¹) = u := by
    dsimp only [u]
    rw [Real.sqrt_inv, div_inv_eq_mul, one_mul, max_comm, one_div]
  rw [hcs_cancel, hu_inv] at hbwd
  have hr_s_nn : 0 ≤ rank1Resp a₀ b₀ a₁ b₁ s := by unfold rank1Resp; positivity
  have hr_cs_nn : 0 ≤ rank1Resp a₀ b₀ a₁ b₁ (c * s) := by unfold rank1Resp; positivity
  have hup := diff_le_of_sq_odds hr_s_nn hK1 hfwd
  have hlo := diff_le_of_sq_odds hr_cs_nn hK1 hbwd
  rw [← hK_tanh, abs_le]
  exact ⟨by linarith, hup⟩

/-- **Theorem 2c (Exact simultaneous attainment of both nonlinear ceilings)**:
For every `c ≥ 1` and `F ≥ 0`, there exist explicit positive weights `(a₀, b₀, a₁, b₁)` obeying
`a₁ b₀ = exp(F) a₀ b₁` that simultaneously attain exact equality in BOTH
`nonlinear_odds_ratio_bound` and `nonlinear_occupancy_shift` at `s = 1`. -/
theorem nonlinear_bounds_attained {c F : ℝ} (hc : 1 ≤ c) :
    let u := Real.sqrt c
    let t := Real.exp (F / 2)
    ∃ a₀ b₀ a₁ b₁ : ℝ, 0 < a₀ ∧ 0 < b₀ ∧ 0 < a₁ ∧ 0 < b₁ ∧
      a₁ * b₀ = Real.exp F * (a₀ * b₁) ∧
      rank1Resp a₀ b₀ a₁ b₁ c * (1 - rank1Resp a₀ b₀ a₁ b₁ 1)
        = ((1 + u * t) / (u + t)) ^ 2
          * (rank1Resp a₀ b₀ a₁ b₁ 1 * (1 - rank1Resp a₀ b₀ a₁ b₁ c)) ∧
      rank1Resp a₀ b₀ a₁ b₁ c - rank1Resp a₀ b₀ a₁ b₁ 1
        = Real.tanh (Real.log c / 4) * Real.tanh (F / 4) := by
  intro u t
  have hu_pos : 0 < u := Real.sqrt_pos.mpr (by linarith)
  have ht_pos : 0 < t := Real.exp_pos _
  have hu_sq : u ^ 2 = c := Real.sq_sqrt (by linarith)
  have ht_sq : t ^ 2 = Real.exp F := by dsimp only [t]; rw [sq, ← Real.exp_add]; congr 1; ring
  have hu_exp : u = Real.exp (Real.log c / 2) := by
    dsimp only [u]
    rw [Real.sqrt_eq_iff_eq_sq (by linarith) (le_of_lt (Real.exp_pos _)), sq, ← Real.exp_add,
      show Real.log c / 2 + Real.log c / 2 = Real.log c by ring, Real.exp_log (by linarith)]
  -- Choose a₀ = u, b₀ = u * t, a₁ = t, b₁ = 1:
  -- check a₁ * b₀ = u * t² = exp(F) * (a₀ * b₁)!
  -- r(1) = (u + t) / ((u + 1)(t + 1)), r(c) = (u + u² t) / (u (u + 1)(t + 1)) = (1 + u t) / ((u + 1)(t + 1))!
  refine ⟨u, u * t, t, 1, hu_pos, mul_pos hu_pos ht_pos, ht_pos, zero_lt_one, ?_, ?_, ?_⟩
  · rw [← ht_sq]; ring
  · have hr1 : rank1Resp u (u * t) t 1 1 = (u + t) / ((u + 1) * (t + 1)) := by
      unfold rank1Resp
      have h1 : (u + u * t) + (t + 1) * 1 = (u + 1) * (t + 1) := by ring
      rw [h1]; ring
    have hrc : rank1Resp u (u * t) t 1 c = (1 + u * t) / ((u + 1) * (t + 1)) := by
      unfold rank1Resp
      rw [← hu_sq]
      have hnum : u + t * u ^ 2 = u * (1 + u * t) := by ring
      have hden : (u + u * t) + (t + 1) * u ^ 2 = u * ((u + 1) * (t + 1)) := by ring
      rw [hnum, hden, mul_div_mul_left _ _ (ne_of_gt hu_pos)]
    rw [hr1, hrc]
    have h1 : (u + 1) * (t + 1) ≠ 0 := by positivity
    have h2 : u + t ≠ 0 := by positivity
    field_simp [h1, h2]
    ring
  · have hr1 : rank1Resp u (u * t) t 1 1 = (u + t) / ((u + 1) * (t + 1)) := by
      unfold rank1Resp
      have h1 : (u + u * t) + (t + 1) * 1 = (u + 1) * (t + 1) := by ring
      rw [h1]; ring
    have hrc : rank1Resp u (u * t) t 1 c = (1 + u * t) / ((u + 1) * (t + 1)) := by
      unfold rank1Resp
      rw [← hu_sq]
      have hnum : u + t * u ^ 2 = u * (1 + u * t) := by ring
      have hden : (u + u * t) + (t + 1) * u ^ 2 = u * ((u + 1) * (t + 1)) := by ring
      rw [hnum, hden, mul_div_mul_left _ _ (ne_of_gt hu_pos)]
    rw [hr1, hrc, ← exp_ratio_eq_tanh (Real.log c), ← exp_ratio_eq_tanh F, ← hu_exp]
    have h1 : u + 1 ≠ 0 := by positivity
    have h2 : t + 1 ≠ 0 := by positivity
    field_simp [h1, h2]
    ring

/-! ### Part 3: Infinitesimal Rank-1 Bound, Composition Law, and Energy Cost -/

/-- **Theorem 3 (infinitesimal limit of the rank-1 bound; same form as the OGH 2020 bound)**.
This is proved only under the rank-1 cross-ratio hypothesis below; it is not the general-network
Owen–Gingrich–Horowitz theorem.
For any positive tree-partitioned weights obeying `exp(-F) a₀ b₁ ≤ a₁ b₀ ≤ exp(F) a₀ b₁` and any `s > 0`,
`|s r'(s)| ≤ r(s)(1 - r(s)) * tanh(F / 4) ≤ (1 / 4) * tanh(F / 4)`. -/
theorem infinitesimal_rank1_bound {a₀ b₀ a₁ b₁ s F : ℝ}
    (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) (ha₁ : 0 < a₁) (hb₁ : 0 < b₁)
    (hs : 0 < s) (hF : 0 ≤ F)
    (haff_lo : Real.exp (-F) * (a₀ * b₁) ≤ a₁ * b₀)
    (haff_hi : a₁ * b₀ ≤ Real.exp F * (a₀ * b₁)) :
    |s * rank1Deriv a₀ b₀ a₁ b₁ s|
      ≤ rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s) * Real.tanh (F / 4) ∧
    |s * rank1Deriv a₀ b₀ a₁ b₁ s| ≤ (1 / 4 : ℝ) * Real.tanh (F / 4) := by
  set t := Real.exp (F / 2)
  have ht1 : 1 ≤ t := Real.one_le_exp (by linarith)
  have ht2 : t ^ 2 = Real.exp F := by dsimp only [t]; rw [sq, ← Real.exp_add]; congr 1; ring
  have hden : 0 < (a₀ + b₀) + (a₁ + b₁) * s := by positivity
  have hden2 : 0 < ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2 := pow_pos hden 2
  have hpt : |s * rank1Deriv a₀ b₀ a₁ b₁ s|
      ≤ rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s) * Real.tanh (F / 4) := by
    rw [← exp_ratio_eq_tanh F]
    have hlhs : ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2 * (s * rank1Deriv a₀ b₀ a₁ b₁ s)
        = (a₁ * b₀ - a₀ * b₁) * s := by
      unfold rank1Deriv; field_simp [ne_of_gt hden2]
    have hrhs : ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2
        * (rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s))
        = (a₀ + a₁ * s) * (b₀ + b₁ * s) := by
      unfold rank1Resp; field_simp [ne_of_gt hden]; ring
    -- Prove |(a₁ b₀ - a₀ b₁) s| ≤ (a₀ + a₁ s)(b₀ + b₁ s) * ((t - 1) / (t + 1)) via AM-GM!
    have hcore : |(a₁ * b₀ - a₀ * b₁) * s|
        ≤ (a₀ + a₁ * s) * (b₀ + b₁ * s) * ((t - 1) / (t + 1)) := by
      set P := Real.sqrt (a₁ * b₀)
      set Q := Real.sqrt (a₀ * b₁)
      have hP0 : 0 ≤ P := Real.sqrt_nonneg _
      have hQ0 : 0 ≤ Q := Real.sqrt_nonneg _
      have hP2 : P ^ 2 = a₁ * b₀ := Real.sq_sqrt (by positivity)
      have hQ2 : Q ^ 2 = a₀ * b₁ := Real.sq_sqrt (by positivity)
      have hamgm : (P + Q) ^ 2 * s ≤ (a₀ + a₁ * s) * (b₀ + b₁ * s) := by
        have hsq : 0 ≤ (Real.sqrt (a₀ * b₀) - Real.sqrt (a₁ * b₁) * s) ^ 2 := sq_nonneg _
        have h1 : Real.sqrt (a₀ * b₀) ^ 2 = a₀ * b₀ := Real.sq_sqrt (by positivity)
        have h2 : Real.sqrt (a₁ * b₁) ^ 2 = a₁ * b₁ := Real.sq_sqrt (by positivity)
        have h3 : Real.sqrt (a₀ * b₀) * Real.sqrt (a₁ * b₁) = P * Q := by
          dsimp only [P, Q]
          rw [← Real.sqrt_mul (by positivity), ← Real.sqrt_mul (by positivity)]
          congr 1; ring
        have hexp_sq : (Real.sqrt (a₀ * b₀) - Real.sqrt (a₁ * b₁) * s) ^ 2
            = Real.sqrt (a₀ * b₀) ^ 2 - 2 * (Real.sqrt (a₀ * b₀) * Real.sqrt (a₁ * b₁)) * s
              + Real.sqrt (a₁ * b₁) ^ 2 * s ^ 2 := by ring
        rw [h1, h2, h3] at hexp_sq
        have hdiff : (a₀ + a₁ * s) * (b₀ + b₁ * s) - (P + Q) ^ 2 * s
            = a₀ * b₀ - 2 * (P * Q) * s + a₁ * b₁ * s ^ 2 := by
          have : (P + Q) ^ 2 = P ^ 2 + 2 * (P * Q) + Q ^ 2 := by ring
          rw [this, hP2, hQ2]; ring
        linarith
      have ht1_pos : 0 < t + 1 := by linarith
      have hPtQ : P ≤ t * Q := by
        rw [Real.sqrt_le_left (by positivity), mul_pow, hQ2, ht2]
        exact haff_hi
      have hQtP : Q ≤ t * P := by
        rw [Real.sqrt_le_left (by positivity), mul_pow, hP2, ht2]
        have hmul := mul_le_mul_of_nonneg_left haff_lo (le_of_lt (Real.exp_pos F))
        have hcancel : Real.exp F * (Real.exp (-F) * (a₀ * b₁)) = a₀ * b₁ := by
          rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
        linarith
      rw [abs_le]
      constructor
      · -- -( (a₀ + a₁ s)(b₀ + b₁ s) * ((t-1)/(t+1)) ) ≤ (a₁ b₀ - a₀ b₁) s
        have h1 : (t + 1) * (Q ^ 2 - P ^ 2) ≤ (t - 1) * (P + Q) ^ 2 := by
          have hident : (t - 1) * (P + Q) ^ 2 - (t + 1) * (Q ^ 2 - P ^ 2) = 2 * (P + Q) * (t * P - Q) := by ring
          have hnn : 0 ≤ 2 * (P + Q) * (t * P - Q) :=
            mul_nonneg (by linarith) (by linarith)
          linarith
        have h2 : (t + 1) * ((a₀ * b₁ - a₁ * b₀) * s) ≤ (t - 1) * ((a₀ + a₁ * s) * (b₀ + b₁ * s)) := by
          rw [← hQ2, ← hP2]
          have hA := mul_le_mul_of_nonneg_right h1 (le_of_lt hs)
          have hB := mul_le_mul_of_nonneg_left hamgm (by linarith : 0 ≤ t - 1)
          have hA' : (t + 1) * ((Q ^ 2 - P ^ 2) * s) ≤ (t - 1) * ((P + Q) ^ 2 * s) := by linarith
          exact le_trans hA' hB
        have h3 : (a₀ * b₁ - a₁ * b₀) * s ≤ (a₀ + a₁ * s) * (b₀ + b₁ * s) * ((t - 1) / (t + 1)) := by
          rw [mul_div_assoc', le_div_iff₀ ht1_pos]; linarith
        linarith
      · -- (a₁ b₀ - a₀ b₁) s ≤ (a₀ + a₁ s)(b₀ + b₁ s) * ((t-1)/(t+1))
        have h1 : (t + 1) * (P ^ 2 - Q ^ 2) ≤ (t - 1) * (P + Q) ^ 2 := by
          have hident : (t - 1) * (P + Q) ^ 2 - (t + 1) * (P ^ 2 - Q ^ 2) = 2 * (P + Q) * (t * Q - P) := by ring
          have hnn : 0 ≤ 2 * (P + Q) * (t * Q - P) :=
            mul_nonneg (by linarith) (by linarith)
          linarith
        have h2 : (t + 1) * ((a₁ * b₀ - a₀ * b₁) * s) ≤ (t - 1) * ((a₀ + a₁ * s) * (b₀ + b₁ * s)) := by
          rw [← hQ2, ← hP2]
          have hA := mul_le_mul_of_nonneg_right h1 (le_of_lt hs)
          have hB := mul_le_mul_of_nonneg_left hamgm (by linarith : 0 ≤ t - 1)
          have hA' : (t + 1) * ((P ^ 2 - Q ^ 2) * s) ≤ (t - 1) * ((P + Q) ^ 2 * s) := by linarith
          exact le_trans hA' hB
        rw [mul_div_assoc', le_div_iff₀ ht1_pos]; linarith
    have hmul : ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2 * |s * rank1Deriv a₀ b₀ a₁ b₁ s|
        ≤ ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2
          * (rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s) * ((t - 1) / (t + 1))) := by
      have h1 : ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2 * |s * rank1Deriv a₀ b₀ a₁ b₁ s|
          = |(a₁ * b₀ - a₀ * b₁) * s| := by
        rw [← abs_of_pos hden2, ← abs_mul, hlhs]
      have h2 : ((a₀ + b₀) + (a₁ + b₁) * s) ^ 2
          * (rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s) * ((t - 1) / (t + 1)))
          = (a₀ + a₁ * s) * (b₀ + b₁ * s) * ((t - 1) / (t + 1)) := by
        rw [← mul_assoc, hrhs]
      rw [h1, h2]
      exact hcore
    exact le_of_mul_le_mul_left hmul hden2
  have hquad : rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ s) ≤ 1 / 4 := by
    nlinarith [sq_nonneg (rank1Resp a₀ b₀ a₁ b₁ s - 1 / 2)]
  have htanh_nn : 0 ≤ Real.tanh (F / 4) := by
    rw [← exp_ratio_eq_tanh F]; exact div_nonneg (by linarith) (by linarith)
  exact ⟨hpt, le_trans hpt (mul_le_mul_of_nonneg_right hquad htanh_nn)⟩

/-- **Theorem 4 (Multi-edge sequential composition law)**:
For any sequence of `m + 1` occupancies `r : Fin (m + 1) → (0, 1)` where each step `k` obeys a
single-edge nonlinear odds-ratio bound with factor `K k = (1 + u_k t_k) / (u_k + t_k) ≥ 1`,
the end-to-end odds ratio obeys `r(m)(1 - r(0)) ≤ (∏_k K_k)² * r(0)(1 - r(m))` and
`|r(m) - r(0)| ≤ tanh((1/2) ∑_k ln K_k)`. -/
theorem multi_edge_composition {m : ℕ} (r : Fin (m + 1) → ℝ) (K : Fin m → ℝ)
    (hr0 : ∀ i, 0 < r i) (hr1 : ∀ i, r i < 1) (hK : ∀ k, 1 ≤ K k)
    (hstep_fwd : ∀ k : Fin m,
      r k.succ * (1 - r k.castSucc) ≤ (K k) ^ 2 * (r k.castSucc * (1 - r k.succ)))
    (hstep_bwd : ∀ k : Fin m,
      r k.castSucc * (1 - r k.succ) ≤ (K k) ^ 2 * (r k.succ * (1 - r k.castSucc))) :
    r (Fin.last m) * (1 - r 0)
      ≤ (∏ k : Fin m, K k) ^ 2 * (r 0 * (1 - r (Fin.last m))) ∧
    |r (Fin.last m) - r 0|
      ≤ Real.tanh ((1 / 2 : ℝ) * ∑ k : Fin m, Real.log (K k)) := by
  have hprod_ge1 : 1 ≤ ∏ k : Fin m, K k := by
    have hrec : ∀ (s : Finset (Fin m)), 1 ≤ ∏ k ∈ s, K k := by
      intro s
      induction s using Finset.induction with
      | empty => simp
      | insert a s ha ih =>
        rw [Finset.prod_insert ha]
        have := hK a
        nlinarith
    exact hrec Finset.univ
  have hchain : ∀ (f : Fin (m + 1) → ℝ),
      (∀ i, 0 < f i) → (∀ i, f i < 1) →
      (∀ k : Fin m, f k.succ * (1 - f k.castSucc) ≤ (K k) ^ 2 * (f k.castSucc * (1 - f k.succ))) →
      f (Fin.last m) * (1 - f 0) ≤ (∏ k : Fin m, K k) ^ 2 * (f 0 * (1 - f (Fin.last m))) := by
    intro f hf0 hf1 hst
    -- Write in odds o i = f i / (1 - f i) > 0: o (k.succ) ≤ (K k)² * o (k.castSucc)!
    let o : Fin (m + 1) → ℝ := fun i => f i / (1 - f i)
    have ho_pos : ∀ i, 0 < o i := fun i => div_pos (hf0 i) (sub_pos.mpr (hf1 i))
    have ho_step : ∀ k : Fin m, o k.succ ≤ (K k) ^ 2 * o k.castSucc := by
      intro k
      dsimp only [o]
      rw [div_le_iff₀ (sub_pos.mpr (hf1 k.succ))]
      have h1 := hst k
      have hd0 : 0 < 1 - f k.castSucc := sub_pos.mpr (hf1 k.castSucc)
      have hdiv := div_le_div_of_nonneg_right h1 (le_of_lt hd0)
      have hl : f k.succ * (1 - f k.castSucc) / (1 - f k.castSucc) = f k.succ :=
        mul_div_cancel_right₀ _ (ne_of_gt hd0)
      have hr : (K k) ^ 2 * (f k.castSucc * (1 - f k.succ)) / (1 - f k.castSucc)
          = (K k) ^ 2 * (f k.castSucc / (1 - f k.castSucc)) * (1 - f k.succ) := by
        field_simp [ne_of_gt hd0]
      linarith
    have ho_tele : ∀ j : ℕ, (hj : j ≤ m) →
        o ⟨j, Nat.lt_succ_of_le hj⟩
          ≤ (∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < j), (K k) ^ 2) * o 0 := by
      intro j
      induction j with
      | zero =>
        intro _; simp
      | succ p ih =>
        intro hp
        have hpm : p < m := Nat.lt_of_succ_le hp
        let kp : Fin m := ⟨p, hpm⟩
        have h1 := ho_step kp
        have h2 := ih (Nat.le_of_lt hpm)
        have hKp2 : 0 ≤ (K kp) ^ 2 := sq_nonneg _
        have hcomb : o ⟨p + 1, Nat.lt_succ_of_le hp⟩
            ≤ (K kp) ^ 2 * ((∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p), (K k) ^ 2) * o 0) :=
          le_trans h1 (mul_le_mul_of_nonneg_left h2 hKp2)
        have hfilt : Finset.univ.filter (fun k : Fin m => (k : ℕ) < p + 1)
            = insert kp (Finset.univ.filter (fun k : Fin m => (k : ℕ) < p)) := by
          ext k
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, kp]
          constructor
          · intro hk
            rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | heq
            · exact Or.inr hlt
            · exact Or.inl (Fin.ext heq)
          · rintro (rfl | hlt)
            · exact Nat.lt_succ_self p
            · exact Nat.lt_succ_of_lt hlt
        have hnotmem : kp ∉ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p) := by
          simp [kp]
        rw [hfilt, Finset.prod_insert hnotmem]
        linarith
    have hlast := ho_tele m (le_refl m)
    have hall : Finset.univ.filter (fun k : Fin m => (k : ℕ) < m) = Finset.univ := by
      ext k; simp
    rw [hall, Finset.prod_pow] at hlast
    have hlast' : o (Fin.last m) ≤ (∏ k : Fin m, K k) ^ 2 * o 0 := hlast
    dsimp only [o] at hlast'
    have hdm : 0 < 1 - f (Fin.last m) := sub_pos.mpr (hf1 (Fin.last m))
    have hd0 : 0 < 1 - f 0 := sub_pos.mpr (hf1 0)
    have hmul := mul_le_mul_of_nonneg_right hlast' (le_of_lt (mul_pos hdm hd0))
    have hl : f (Fin.last m) / (1 - f (Fin.last m)) * ((1 - f (Fin.last m)) * (1 - f 0))
        = f (Fin.last m) * (1 - f 0) := by field_simp [ne_of_gt hdm]
    have hr : (∏ k : Fin m, K k) ^ 2 * (f 0 / (1 - f 0)) * ((1 - f (Fin.last m)) * (1 - f 0))
        = (∏ k : Fin m, K k) ^ 2 * (f 0 * (1 - f (Fin.last m))) := by field_simp [ne_of_gt hd0]
    linarith
  have hfwd := hchain r hr0 hr1 hstep_fwd
  -- Reverse chain for the lower bound on r(m) - r(0)
  have hbwd : r 0 * (1 - r (Fin.last m)) ≤ (∏ k : Fin m, K k) ^ 2 * (r (Fin.last m) * (1 - r 0)) := by
    let o : Fin (m + 1) → ℝ := fun i => r i / (1 - r i)
    have ho_step : ∀ k : Fin m, o k.castSucc ≤ (K k) ^ 2 * o k.succ := by
      intro k; dsimp only [o]
      rw [div_le_iff₀ (sub_pos.mpr (hr1 k.castSucc))]
      have h1 := hstep_bwd k
      have hd1 : 0 < 1 - r k.succ := sub_pos.mpr (hr1 k.succ)
      have hdiv := div_le_div_of_nonneg_right h1 (le_of_lt hd1)
      have hl : r k.castSucc * (1 - r k.succ) / (1 - r k.succ) = r k.castSucc :=
        mul_div_cancel_right₀ _ (ne_of_gt hd1)
      have hr : (K k) ^ 2 * (r k.succ * (1 - r k.castSucc)) / (1 - r k.succ)
          = (K k) ^ 2 * (r k.succ / (1 - r k.succ)) * (1 - r k.castSucc) := by
        field_simp [ne_of_gt hd1]
      linarith
    have ho_tele : ∀ j : ℕ, (hj : j ≤ m) →
        o 0 ≤ (∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < j), (K k) ^ 2)
              * o ⟨j, Nat.lt_succ_of_le hj⟩ := by
      intro j
      induction j with
      | zero => intro _; simp
      | succ p ih =>
        intro hp
        have hpm : p < m := Nat.lt_of_succ_le hp
        let kp : Fin m := ⟨p, hpm⟩
        have h1 := ho_step kp
        have h2 := ih (Nat.le_of_lt hpm)
        have hprod_nn : 0 ≤ ∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p), (K k) ^ 2 :=
          Finset.prod_nonneg fun k _ => sq_nonneg _
        have hcomb := le_trans h2 (mul_le_mul_of_nonneg_left h1 hprod_nn)
        have hfilt : Finset.univ.filter (fun k : Fin m => (k : ℕ) < p + 1)
            = insert kp (Finset.univ.filter (fun k : Fin m => (k : ℕ) < p)) := by
          ext k
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, kp]
          constructor
          · intro hk
            rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | heq
            · exact Or.inr hlt
            · exact Or.inl (Fin.ext heq)
          · rintro (rfl | hlt)
            · exact Nat.lt_succ_self p
            · exact Nat.lt_succ_of_lt hlt
        have hnotmem : kp ∉ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p) := by simp [kp]
        rw [hfilt, Finset.prod_insert hnotmem]
        have hre : (∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p), (K k) ^ 2)
              * ((K kp) ^ 2 * o ⟨p + 1, Nat.lt_succ_of_le hp⟩)
            = (K kp) ^ 2 * (∏ k ∈ Finset.univ.filter (fun k : Fin m => (k : ℕ) < p), (K k) ^ 2)
              * o ⟨p + 1, Nat.lt_succ_of_le hp⟩ := by ring
        exact hre ▸ hcomb
    have hlast := ho_tele m (le_refl m)
    have hall : Finset.univ.filter (fun k : Fin m => (k : ℕ) < m) = Finset.univ := by
      ext k; simp
    rw [hall, Finset.prod_pow] at hlast
    have hlast' : o 0 ≤ (∏ k : Fin m, K k) ^ 2 * o (Fin.last m) := hlast
    dsimp only [o] at hlast'
    have hdm : 0 < 1 - r (Fin.last m) := sub_pos.mpr (hr1 (Fin.last m))
    have hd0 : 0 < 1 - r 0 := sub_pos.mpr (hr1 0)
    have hmul := mul_le_mul_of_nonneg_right hlast' (le_of_lt (mul_pos hdm hd0))
    have hl : r 0 / (1 - r 0) * ((1 - r (Fin.last m)) * (1 - r 0))
        = r 0 * (1 - r (Fin.last m)) := by field_simp [ne_of_gt hd0]
    have hr : (∏ k : Fin m, K k) ^ 2 * (r (Fin.last m) / (1 - r (Fin.last m)))
          * ((1 - r (Fin.last m)) * (1 - r 0))
        = (∏ k : Fin m, K k) ^ 2 * (r (Fin.last m) * (1 - r 0)) := by field_simp [ne_of_gt hdm]
    linarith
  refine ⟨hfwd, ?_⟩
  set P := ∏ k : Fin m, K k
  have hP_pos : 0 < P := lt_of_lt_of_le zero_lt_one hprod_ge1
  have hlogP : Real.log P = ∑ k : Fin m, Real.log (K k) := by
    dsimp only [P]
    exact Real.log_prod fun k _ => ne_of_gt (lt_of_lt_of_le zero_lt_one (hK k))
  have htanh_eq : (P - 1) / (P + 1) = Real.tanh ((1 / 2 : ℝ) * ∑ k : Fin m, Real.log (K k)) := by
    rw [← hlogP, show (1 / 2 : ℝ) * Real.log P = (2 * Real.log P) / 4 by ring, ← exp_ratio_eq_tanh]
    rw [show 2 * Real.log P / 2 = Real.log P by ring, Real.exp_log hP_pos]
  rw [← htanh_eq, abs_le]
  have hup := diff_le_of_sq_odds (le_of_lt (hr0 0)) hprod_ge1 hfwd
  have hlo := diff_le_of_sq_odds (le_of_lt (hr0 (Fin.last m))) hprod_ge1 hbwd
  exact ⟨by linarith, hup⟩

/-- **Theorem 5 (Minimum cross-ratio parameter F for a finite-perturbation switch)**:
Switching active occupancy from `r(s) ≤ θ_off` to `r(c s) ≥ θ_on` (`0 < θ_off < θ_on < 1`)
via a single-edge perturbation of strength `u = max (√c) (1 / √c)` requires:
1. hard kinetic capacity `√R_req < u` (where `R_req = θ_on (1 - θ_off) / (θ_off (1 - θ_on))`),
   whenever `F < ∞`, and
2. minimum cross-ratio parameter `F` `F ≥ 2 ln((u √R_req - 1) / (u - √R_req))`. -/
theorem min_affinity_for_switch {a₀ b₀ a₁ b₁ s c F θ_off θ_on : ℝ}
    (ha₀ : 0 < a₀) (hb₀ : 0 < b₀) (ha₁ : 0 < a₁) (hb₁ : 0 < b₁)
    (hs : 0 < s) (hc : 0 < c) (hF : 0 ≤ F)
    (haff_lo : Real.exp (-F) * (a₀ * b₁) ≤ a₁ * b₀)
    (haff_hi : a₁ * b₀ ≤ Real.exp F * (a₀ * b₁))
    (hθ0 : 0 < θ_off) (hθ_lt : θ_off < θ_on) (hθ1 : θ_on < 1)
    (h_off : rank1Resp a₀ b₀ a₁ b₁ s ≤ θ_off)
    (h_on : θ_on ≤ rank1Resp a₀ b₀ a₁ b₁ (c * s)) :
    let u := max (Real.sqrt c) (1 / Real.sqrt c)
    let R := (θ_on * (1 - θ_off)) / (θ_off * (1 - θ_on))
    Real.sqrt R < u ∧
      2 * Real.log ((u * Real.sqrt R - 1) / (u - Real.sqrt R)) ≤ F := by
  intro u R
  set t := Real.exp (F / 2)
  have ht1 : 1 ≤ t := Real.one_le_exp (by linarith)
  have hu1 : 1 ≤ u := by
    dsimp only [u]
    have hsp : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
    rcases le_total 1 (Real.sqrt c) with h | h
    · exact le_trans h (le_max_left _ _)
    · exact le_trans ((one_le_div hsp).mpr h) (le_max_right _ _)
  have hR_gt1 : 1 < R := by
    dsimp only [R]
    rw [one_lt_div (mul_pos hθ0 (by linarith))]
    nlinarith
  have hsR_gt1 : 1 < Real.sqrt R := by
    rw [Real.lt_sqrt zero_le_one]; simpa using hR_gt1
  have hbar := nonlinear_odds_ratio_bound ha₀ hb₀ ha₁ hb₁ hs hc hF haff_lo haff_hi
  have hr_on_le1 : rank1Resp a₀ b₀ a₁ b₁ (c * s) ≤ 1 := by
    unfold rank1Resp
    rw [div_le_one (by positivity)]
    have hb1cs : 0 < b₁ * (c * s) := by positivity
    linarith
  have hr_off_nn : 0 ≤ rank1Resp a₀ b₀ a₁ b₁ s := by unfold rank1Resp; positivity
  have hnum_le : θ_on * (1 - θ_off)
      ≤ rank1Resp a₀ b₀ a₁ b₁ (c * s) * (1 - rank1Resp a₀ b₀ a₁ b₁ s) :=
    mul_le_mul h_on (by linarith) (by linarith) (le_trans (by linarith) h_on)
  have hden_le : rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ (c * s))
      ≤ θ_off * (1 - θ_on) :=
    mul_le_mul h_off (by linarith) (by linarith) (le_of_lt hθ0)
  have hR_le : R ≤ ((1 + u * t) / (u + t)) ^ 2 := by
    dsimp only [R]
    rw [div_le_iff₀ (mul_pos hθ0 (by linarith))]
    have h1 := le_trans hnum_le hbar
    have h2 : ((1 + u * t) / (u + t)) ^ 2
        * (rank1Resp a₀ b₀ a₁ b₁ s * (1 - rank1Resp a₀ b₀ a₁ b₁ (c * s)))
        ≤ ((1 + u * t) / (u + t)) ^ 2 * (θ_off * (1 - θ_on)) :=
      mul_le_mul_of_nonneg_left hden_le (sq_nonneg _)
    exact le_trans h1 h2
  have hsR_le : Real.sqrt R ≤ (1 + u * t) / (u + t) := by
    rw [Real.sqrt_le_left (by positivity)]
    exact hR_le
  have hu_gt_sR : Real.sqrt R < u := by
    have hlt_u : (1 + u * t) / (u + t) < u := by
      rw [div_lt_iff₀ (by linarith : 0 < u + t)]
      have hu_gt1 : 1 < u := by
        by_contra hle
        have hu_eq1 : u = 1 := le_antisymm (not_lt.mp hle) hu1
        rw [hu_eq1] at hsR_le
        have : (1 + 1 * t) / (1 + t) = 1 := by field_simp [show 1 + t ≠ 0 by linarith]
        linarith
      nlinarith
    exact lt_of_le_of_lt hsR_le hlt_u
  refine ⟨hu_gt_sR, ?_⟩
  have hcross : Real.sqrt R * (u + t) ≤ 1 + u * t := (le_div_iff₀ (by linarith : 0 < u + t)).mp hsR_le
  have hnum_pos : 0 < u * Real.sqrt R - 1 := by nlinarith
  have hden_pos : 0 < u - Real.sqrt R := by linarith
  have ht_ge : (u * Real.sqrt R - 1) / (u - Real.sqrt R) ≤ t := by
    rw [div_le_iff₀ hden_pos]; linarith
  have hlog := Real.log_le_log (div_pos hnum_pos hden_pos) ht_ge
  dsimp only [t] at hlog
  rw [Real.log_exp] at hlog
  linarith

/-! ### Part 4: Continuous-Time Markov `N`-Ring Theorem -/

/-- Position of vertex `v` along the `N`-ring (`N = n + 2`) opened by deleting edge `m`
(between `m` and `m + 1`): `pos = 0` at `m + 1` and `pos = n + 1` at `m`. -/
def ringPos (n : ℕ) (m v : Fin (n + 2)) : ℕ :=
  if m.val < v.val then v.val - m.val - 1 else v.val + (n + 1) - m.val

/-- Weight of the spanning tree `T_m` (deleting edge `m`) directed toward root `i` on the `N`-ring. -/
noncomputable def ringTreeWeight {n : ℕ} (kf kb : Fin (n + 2) → ℝ) (m i : Fin (n + 2)) : ℝ :=
  ∏ r ∈ (Finset.univ : Finset (Fin (n + 2))).erase m,
    if ringPos n m r < ringPos n m i then kf r else kb r

/-- Unnormalized Kirchhoff steady-state weight `ρ(i) = ∑_m w(T_m → i)` on the `N`-ring. -/
noncomputable def ringSteadyWeight {n : ℕ} (kf kb : Fin (n + 2) → ℝ) (i : Fin (n + 2)) : ℝ :=
  ∑ m : Fin (n + 2), ringTreeWeight kf kb m i

lemma fin_succ_val {n : ℕ} (r : Fin (n + 2)) :
    (r + 1).val = if r.val + 1 < n + 2 then r.val + 1 else 0 := by
  have hval : (r + 1).val = (r.val + 1) % (n + 2) := rfl
  have hrlt : r.val < n + 2 := r.isLt
  rw [hval]
  split_ifs with h
  · exact Nat.mod_eq_of_lt h
  · have : r.val + 1 = n + 2 := by omega
    rw [this, Nat.mod_self]

lemma ringPos_succ_of_ne {n : ℕ} (m r : Fin (n + 2)) (hr : r ≠ m) :
    ringPos n m (r + 1) = ringPos n m r + 1 := by
  unfold ringPos
  rw [fin_succ_val]
  have hrlt : r.val < n + 2 := r.isLt
  have hmlt : m.val < n + 2 := m.isLt
  have hne : r.val ≠ m.val := fun h => hr (Fin.ext h)
  split_ifs <;> omega

lemma ringPos_self {n : ℕ} (m : Fin (n + 2)) :
    ringPos n m m = n + 1 := by
  unfold ringPos
  have hmlt : m.val < n + 2 := m.isLt
  split_ifs <;> omega

lemma ringPos_self_succ {n : ℕ} (m : Fin (n + 2)) :
    ringPos n m (m + 1) = 0 := by
  unfold ringPos
  rw [fin_succ_val]
  have hmlt : m.val < n + 2 := m.isLt
  split_ifs <;> omega

lemma ringPos_lt_card {n : ℕ} (m v : Fin (n + 2)) :
    ringPos n m v < n + 2 := by
  unfold ringPos
  have hvlt : v.val < n + 2 := v.isLt
  have hmlt : m.val < n + 2 := m.isLt
  split_ifs <;> omega

lemma ringPos_inj {n : ℕ} (m u v : Fin (n + 2)) (h : ringPos n m u = ringPos n m v) : u = v := by
  unfold ringPos at h
  have hu : u.val < n + 2 := u.isLt
  have hv : v.val < n + 2 := v.isLt
  have hm : m.val < n + 2 := m.isLt
  apply Fin.ext
  split_ifs at h <;> omega

/-- **Theorem 6a (Exact constant net flux & continuous-time Markov master-equation stationarity)**:
On any `N`-state ring (`N = n + 2`) with forward rates `kf` and backward rates `kb`, the net flux
`ρ(r) kf(r) - ρ(r + 1) kb(r)` equals `∏_q kf(q) - ∏_q kb(q)` on every edge `r`, so every state `i`
satisfies exact master-equation stationarity
`(ρ(i - 1) kf(i - 1) + ρ(i + 1) kb(i)) - ρ(i) (kf(i) + kb(i - 1)) = 0`. -/
theorem ring_steady_state {n : ℕ} (kf kb : Fin (n + 2) → ℝ) :
    (∀ r : Fin (n + 2),
      ringSteadyWeight kf kb r * kf r - ringSteadyWeight kf kb (r + 1) * kb r
        = (∏ q : Fin (n + 2), kf q) - (∏ q : Fin (n + 2), kb q)) ∧
    (∀ i : Fin (n + 2),
      (ringSteadyWeight kf kb (i - 1) * kf (i - 1) + ringSteadyWeight kf kb (i + 1) * kb i)
        - ringSteadyWeight kf kb i * (kf i + kb (i - 1)) = 0) := by
  have hflux : ∀ r : Fin (n + 2),
      ringSteadyWeight kf kb r * kf r - ringSteadyWeight kf kb (r + 1) * kb r
        = (∏ q : Fin (n + 2), kf q) - (∏ q : Fin (n + 2), kb q) := by
    intro r
    unfold ringSteadyWeight
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ r)]
    have hrest : ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase r,
        (ringTreeWeight kf kb m r * kf r - ringTreeWeight kf kb m (r + 1) * kb r) = 0 := by
      refine Finset.sum_eq_zero fun m hm => ?_
      have hne : m ≠ r := (Finset.mem_erase.mp hm).1
      have hr_mem : r ∈ (Finset.univ : Finset (Fin (n + 2))).erase m :=
        Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ r⟩
      have hpos_succ := ringPos_succ_of_ne m r hne.symm
      -- Split ringTreeWeight at edge r: every other edge q has identical direction!
      have hT_r : ringTreeWeight kf kb m r
          = kb r * ∏ q ∈ ((Finset.univ : Finset (Fin (n + 2))).erase m).erase r,
              if ringPos n m q < ringPos n m r then kf q else kb q := by
        unfold ringTreeWeight
        rw [← Finset.mul_prod_erase _ _ hr_mem]
        simp
      have hT_r1 : ringTreeWeight kf kb m (r + 1)
          = kf r * ∏ q ∈ ((Finset.univ : Finset (Fin (n + 2))).erase m).erase r,
              if ringPos n m q < ringPos n m r then kf q else kb q := by
        unfold ringTreeWeight
        rw [← Finset.mul_prod_erase _ _ hr_mem]
        simp only [hpos_succ, lt_add_iff_pos_right, zero_lt_one, ↓reduceIte]
        congr 1
        refine Finset.prod_congr rfl fun q hq => ?_
        have hqr : q ≠ r := (Finset.mem_erase.mp hq).1
        have hqm : q ≠ m := (Finset.mem_erase.mp (Finset.mem_erase.mp hq).2).1
        have hpos_ne : ringPos n m q ≠ ringPos n m r := fun heq => hqr (ringPos_inj m q r heq)
        have hiff : ringPos n m q < ringPos n m r + 1 ↔ ringPos n m q < ringPos n m r := by omega
        simp [hiff]
      rw [hT_r, hT_r1]; ring
    rw [hrest, add_zero]
    -- At m = r: T_r → r uses kf on every q ≠ r, and T_r → r + 1 uses kb on every q ≠ r!
    have hdiag_f : ringTreeWeight kf kb r r * kf r = ∏ q : Fin (n + 2), kf q := by
      unfold ringTreeWeight
      have hall : ∀ q ∈ (Finset.univ : Finset (Fin (n + 2))).erase r,
          (if ringPos n r q < ringPos n r r then kf q else kb q) = kf q := by
        intro q hq
        have hqr : q ≠ r := (Finset.mem_erase.mp hq).1
        have hpos_r : ringPos n r r = n + 1 := ringPos_self r
        have hpos_q : ringPos n r q < n + 1 := by
          have hlt := ringPos_lt_card r q
          have hne : ringPos n r q ≠ n + 1 := fun heq =>
            hqr (ringPos_inj r q r (heq.trans (ringPos_self r).symm))
          omega
        simp [hpos_r, hpos_q]
      rw [Finset.prod_congr rfl hall, mul_comm, Finset.mul_prod_erase _ _ (Finset.mem_univ r)]
    have hdiag_b : ringTreeWeight kf kb r (r + 1) * kb r = ∏ q : Fin (n + 2), kb q := by
      unfold ringTreeWeight
      have hall : ∀ q ∈ (Finset.univ : Finset (Fin (n + 2))).erase r,
          (if ringPos n r q < ringPos n r (r + 1) then kf q else kb q) = kb q := by
        intro q _
        rw [ringPos_self_succ r]
        simp
      rw [Finset.prod_congr rfl hall, mul_comm, Finset.mul_prod_erase _ _ (Finset.mem_univ r)]
    rw [hdiag_f, hdiag_b]
  refine ⟨hflux, fun i => ?_⟩
  have h1 := hflux (i - 1)
  have h2 := hflux i
  have hsub : (i - 1) + 1 = i := sub_add_cancel i 1
  rw [hsub] at h1
  linarith

/-- **Theorem 6b (Exact cycle-affinity ratio theorem on the `N`-state Markov ring)**:
Partitioning the Kirchhoff steady-state weights by whether a spanning tree deletes edge `0` (`m = 0`)
or retains edge `0` (`m ≠ 0`), let
`a₀ = ∑_{i ∈ A} w(T₀ → i)`, `b₀ = ∑_{j ∉ A} w(T₀ → j)`,
`a₁ = ∑_{i ∈ A} ∑_{m ≠ 0} w(T_m → i)`, `b₁ = ∑_{j ∉ A} ∑_{m ≠ 0} w(T_m → j)`,
and `F = ln((∏_q kf q) / (∏_q kb q))`. Then for every state subset `A`:
`exp(-|F|) * (a₀ * b₁) ≤ a₁ * b₀ ≤ exp(|F|) * (a₀ * b₁)`. -/
theorem ring_cycle_affinity_ratio {n : ℕ} {kf kb : Fin (n + 2) → ℝ}
    (hkf : ∀ q, 0 < kf q) (hkb : ∀ q, 0 < kb q) (A : Finset (Fin (n + 2))) :
    let F := Real.log ((∏ q : Fin (n + 2), kf q) / (∏ q : Fin (n + 2), kb q))
    let a₀ := ∑ i ∈ A, ringTreeWeight kf kb 0 i
    let b₀ := ∑ j ∈ Aᶜ, ringTreeWeight kf kb 0 j
    let a₁ := ∑ i ∈ A, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m i
    let b₁ := ∑ j ∈ Aᶜ, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m j
    Real.exp (-|F|) * (a₀ * b₁) ≤ a₁ * b₀ ∧ a₁ * b₀ ≤ Real.exp |F| * (a₀ * b₁) := by
  intro F a₀ b₀ a₁ b₁
  set Pf := ∏ q : Fin (n + 2), kf q
  set Pb := ∏ q : Fin (n + 2), kb q
  have hPf : 0 < Pf := Finset.prod_pos fun q _ => hkf q
  have hPb : 0 < Pb := Finset.prod_pos fun q _ => hkb q
  have hexpF : Real.exp F = Pf / Pb := Real.exp_log (div_pos hPf hPb)
  have hratio_hi : Pf / Pb ≤ Real.exp |F| := by
    rw [← hexpF]; exact Real.exp_le_exp.mpr (le_abs_self F)
  have hratio_lo : Real.exp (-|F|) ≤ Pf / Pb := by
    rw [← hexpF]; exact Real.exp_le_exp.mpr (neg_abs_le F)
  have hinv_hi : Pb / Pf ≤ Real.exp |F| := by
    have h1 : Real.exp (-F) = Pb / Pf := by
      rw [Real.exp_neg, hexpF, inv_div]
    rw [← h1]; exact Real.exp_le_exp.mpr (neg_le_abs F)
  have hinv_lo : Real.exp (-|F|) ≤ Pb / Pf := by
    have h1 : Real.exp (-F) = Pb / Pf := by
      rw [Real.exp_neg, hexpF, inv_div]
    rw [← h1]; exact Real.exp_le_exp.mpr (by linarith [le_abs_self F])
  -- Core pointwise identity: for every m ≠ 0 and every i, j,
  -- w(T_m → i) * w(T_0 → j) = (1 or Pf/Pb or Pb/Pf) * w(T_0 → i) * w(T_m → j)!
  have hpair_bounds : ∀ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0,
      ∀ i j : Fin (n + 2),
        Real.exp (-|F|) * (ringTreeWeight kf kb 0 i * ringTreeWeight kf kb m j)
          ≤ ringTreeWeight kf kb m i * ringTreeWeight kf kb 0 j ∧
        ringTreeWeight kf kb m i * ringTreeWeight kf kb 0 j
          ≤ Real.exp |F| * (ringTreeWeight kf kb 0 i * ringTreeWeight kf kb m j) := by
    intro m hm i j
    have hm0 : m ≠ 0 := (Finset.mem_erase.mp hm).1
    have hpos_m0 : ringPos n 0 m < n + 1 := by
      have hlt := ringPos_lt_card 0 m
      have hne : ringPos n 0 m ≠ n + 1 := fun heq =>
        hm0 (ringPos_inj 0 m 0 (heq.trans (ringPos_self 0).symm))
      omega
    -- Define the two arc multipliers λ_plus (for ringPos 0 i ≤ ringPos 0 m) and λ_minus (for >)!
    -- Actually prove directly for each vertex v:
    -- if ringPos 0 v ≤ ringPos 0 m then
    --   w(T_m → v) * (kb m * ∏_{q : ringPos 0 m < ringPos 0 q ∧ q ≠ 0} kb q)
    --   = w(T_0 → v) * (kf 0 * ∏_{q : ringPos 0 m < ringPos 0 q ∧ q ≠ 0} kf q)
    -- and if ringPos 0 m < ringPos 0 v then
    --   w(T_m → v) * (kf m * ∏_{q : ringPos 0 q < ringPos 0 m ∧ q ≠ 0} kf q)
    --   = w(T_0 → v) * (kb 0 * ∏_{q : ringPos 0 q < ringPos 0 m ∧ q ≠ 0} kb q)!
    let S_lo : Finset (Fin (n + 2)) :=
      ((Finset.univ : Finset (Fin (n + 2))).erase 0).filter (fun q => ringPos n 0 q < ringPos n 0 m)
    let S_hi : Finset (Fin (n + 2)) :=
      ((Finset.univ : Finset (Fin (n + 2))).erase 0).filter (fun q => ringPos n 0 m < ringPos n 0 q)
    let cP : ℝ := (kf 0 * ∏ q ∈ S_hi, kf q) / (kb m * ∏ q ∈ S_hi, kb q)
    let cM : ℝ := (kb 0 * ∏ q ∈ S_lo, kb q) / (kf m * ∏ q ∈ S_lo, kf q)
    have hdenP : 0 < kb m * ∏ q ∈ S_hi, kb q := mul_pos (hkb m) (Finset.prod_pos fun q _ => hkb q)
    have hdenM : 0 < kf m * ∏ q ∈ S_lo, kf q := mul_pos (hkf m) (Finset.prod_pos fun q _ => hkf q)
    have hnumP : 0 < kf 0 * ∏ q ∈ S_hi, kf q := mul_pos (hkf 0) (Finset.prod_pos fun q _ => hkf q)
    have hnumM : 0 < kb 0 * ∏ q ∈ S_lo, kb q := mul_pos (hkb 0) (Finset.prod_pos fun q _ => hkb q)
    -- Helper: split Finset.univ.erase 0 = insert m (S_lo ∪ S_hi)
    have hpart_0 : (Finset.univ : Finset (Fin (n + 2))).erase 0 = insert m (S_lo ∪ S_hi) := by
      ext q
      simp only [Finset.mem_insert, Finset.mem_union, Finset.mem_filter, Finset.mem_erase,
        Finset.mem_univ, and_true, S_lo, S_hi]
      constructor
      · intro hq0
        rcases lt_trichotomy (ringPos n 0 q) (ringPos n 0 m) with hlt | heq | hgt
        · exact Or.inr (Or.inl ⟨hq0, hlt⟩)
        · left
          exact ringPos_inj 0 q m heq
        · exact Or.inr (Or.inr ⟨hq0, hgt⟩)
      · rintro (rfl | ⟨hq0, _⟩ | ⟨hq0, _⟩) <;> assumption
    have hpart_m : (Finset.univ : Finset (Fin (n + 2))).erase m = insert 0 (S_lo ∪ S_hi) := by
      ext q
      simp only [Finset.mem_insert, Finset.mem_union, Finset.mem_filter, Finset.mem_erase,
        Finset.mem_univ, and_true, S_lo, S_hi]
      constructor
      · intro hqm
        by_cases hq0 : q = 0
        · exact Or.inl hq0
        · right
          rcases lt_trichotomy (ringPos n 0 q) (ringPos n 0 m) with hlt | heq | hgt
          · exact Or.inl ⟨hq0, hlt⟩
          · exact (hqm (ringPos_inj 0 q m heq)).elim
          · exact Or.inr ⟨hq0, hgt⟩
      · rintro (rfl | ⟨_, hlt⟩ | ⟨_, hgt⟩)
        · exact hm0.symm
        · intro h; subst h; omega
        · intro h; subst h; omega
    have hdisj_lh : Disjoint S_lo S_hi := by
      rw [Finset.disjoint_left]
      intro q h1 h2
      have := (Finset.mem_filter.mp h1).2
      have := (Finset.mem_filter.mp h2).2
      omega
    have hm_not : m ∉ S_lo ∪ S_hi := by
      simp [S_lo, S_hi]
    have h0_not : (0 : Fin (n + 2)) ∉ S_lo ∪ S_hi := by
      simp [S_lo, S_hi]
    have hPf_split : Pf = kf 0 * kf m * (∏ q ∈ S_lo, kf q) * (∏ q ∈ S_hi, kf q) := by
      dsimp only [Pf]
      rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ 0), hpart_0,
        Finset.prod_insert hm_not, Finset.prod_union hdisj_lh]
      ring
    have hPb_split : Pb = kb 0 * kb m * (∏ q ∈ S_lo, kb q) * (∏ q ∈ S_hi, kb q) := by
      dsimp only [Pb]
      rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ 0), hpart_0,
        Finset.prod_insert hm_not, Finset.prod_union hdisj_lh]
      ring
    have hc_ratio : cP / cM = Pf / Pb := by
      dsimp only [cP, cM]
      rw [hPf_split, hPb_split]
      field_simp [ne_of_gt (hkf 0), ne_of_gt (hkf m), ne_of_gt (hkb 0), ne_of_gt (hkb m),
        ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_lo) => hkf q),
        ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_hi) => hkf q),
        ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_lo) => hkb q),
        ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_hi) => hkb q)]
    -- Prove the exact arc ratio lemma for every vertex v:
    have harc : ∀ v : Fin (n + 2),
        ringTreeWeight kf kb m v
          = (if ringPos n 0 v ≤ ringPos n 0 m then cP else cM) * ringTreeWeight kf kb 0 v := by
      intro v
      unfold ringTreeWeight
      rw [hpart_m, hpart_0, Finset.prod_insert h0_not, Finset.prod_insert hm_not,
        Finset.prod_union hdisj_lh, Finset.prod_union hdisj_lh]
      -- Compute ringPos relationships between 0 and m!
      have hm_gt0 : 0 < m.val := Nat.pos_of_ne_zero fun h => hm0 (Fin.ext h)
      have hpos0_eq : ∀ u : Fin (n + 2), ringPos n 0 u = if u = 0 then n + 1 else u.val - 1 := by
        intro u; unfold ringPos
        have hu : u.val < n + 2 := u.isLt
        by_cases h : u = 0
        · subst h; simp
        · have hu0 : 0 < u.val := Nat.pos_of_ne_zero fun h0 => h (Fin.ext h0)
          simp only [h, ↓reduceIte, Fin.val_zero, hu0]; omega
      have hposm_eq : ∀ u : Fin (n + 2),
          ringPos n m u = if ringPos n 0 u ≤ ringPos n 0 m
                          then ringPos n 0 u + (n + 1 - ringPos n 0 m)
                          else ringPos n 0 u - (ringPos n 0 m + 1) := by
        intro u
        rw [hpos0_eq u, hpos0_eq m]
        unfold ringPos
        have hu : u.val < n + 2 := u.isLt
        have hm' : m.val < n + 2 := m.isLt
        simp only [hm0, ↓reduceIte]
        by_cases hu0 : u = 0
        · subst hu0
          simp only [↓reduceIte, Fin.val_zero, Nat.not_lt_zero, zero_add]
          split_ifs <;> omega
        · have hu_pos : 0 < u.val := Nat.pos_of_ne_zero fun h => hu0 (Fin.ext h)
          simp only [hu0, ↓reduceIte]
          split_ifs <;> omega
      have hpos0_0 : ringPos n 0 0 = n + 1 := ringPos_self 0
      have hposm_0 : ringPos n m 0 = n + 1 - (ringPos n 0 m + 1) := by
        rw [hposm_eq 0, hpos0_0]
        simp only [show ¬(n + 1 ≤ ringPos n 0 m) by omega, ↓reduceIte]
      by_cases hv : ringPos n 0 v ≤ ringPos n 0 m
      · simp only [hv, ↓reduceIte]
        have h0_lt_v : ringPos n m 0 < ringPos n m v := by
          rw [hposm_0, hposm_eq v]; simp only [hv, ↓reduceIte]; omega
        have hm_not_lt_v : ¬(ringPos n 0 m < ringPos n 0 v) := by omega
        have hSlo_same : (∏ q ∈ S_lo, if ringPos n m q < ringPos n m v then kf q else kb q)
            = ∏ q ∈ S_lo, if ringPos n 0 q < ringPos n 0 v then kf q else kb q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hql : ringPos n 0 q < ringPos n 0 m := (Finset.mem_filter.mp hq).2
          have hqle : ringPos n 0 q ≤ ringPos n 0 m := le_of_lt hql
          rw [hposm_eq q, hposm_eq v]; simp only [hqle, hv, ↓reduceIte]
          have hiff : ringPos n 0 q + (n + 1 - ringPos n 0 m)
              < ringPos n 0 v + (n + 1 - ringPos n 0 m) ↔ ringPos n 0 q < ringPos n 0 v := by omega
          simp [hiff]
        have hShi_m : (∏ q ∈ S_hi, if ringPos n m q < ringPos n m v then kf q else kb q)
            = ∏ q ∈ S_hi, kf q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hqh : ringPos n 0 m < ringPos n 0 q := (Finset.mem_filter.mp hq).2
          have hqlt : ringPos n 0 q < n + 2 := ringPos_lt_card 0 q
          have hqnot : ¬(ringPos n 0 q ≤ ringPos n 0 m) := by omega
          rw [hposm_eq q, hposm_eq v]; simp only [hqnot, hv, ↓reduceIte]
          have hlt_mv : ringPos n 0 q - (ringPos n 0 m + 1)
              < ringPos n 0 v + (n + 1 - ringPos n 0 m) := by omega
          simp only [hlt_mv, ↓reduceIte]
        have hShi_0 : (∏ q ∈ S_hi, if ringPos n 0 q < ringPos n 0 v then kf q else kb q)
            = ∏ q ∈ S_hi, kb q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hqh : ringPos n 0 m < ringPos n 0 q := (Finset.mem_filter.mp hq).2
          have hnot : ¬(ringPos n 0 q < ringPos n 0 v) := by omega
          simp only [hnot, ↓reduceIte]
        simp only [h0_lt_v, hm_not_lt_v, ↓reduceIte]
        rw [hSlo_same, hShi_m, hShi_0]
        dsimp only [cP]
        field_simp [ne_of_gt (hkb m), ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_hi) => hkb q)]
      · simp only [hv, ↓reduceIte]
        have h0_not_lt_v : ¬(ringPos n m 0 < ringPos n m v) := by
          rw [hposm_0, hposm_eq v]; simp only [hv, ↓reduceIte]
          have hvlt : ringPos n 0 v ≤ n + 1 := Nat.lt_succ_iff.mp (ringPos_lt_card 0 v)
          omega
        have hm_lt_v : ringPos n 0 m < ringPos n 0 v := by omega
        have hShi_same : (∏ q ∈ S_hi, if ringPos n m q < ringPos n m v then kf q else kb q)
            = ∏ q ∈ S_hi, if ringPos n 0 q < ringPos n 0 v then kf q else kb q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hqh : ringPos n 0 m < ringPos n 0 q := (Finset.mem_filter.mp hq).2
          have hqnot : ¬(ringPos n 0 q ≤ ringPos n 0 m) := by omega
          rw [hposm_eq q, hposm_eq v]; simp only [hqnot, hv, ↓reduceIte]
          have hiff : ringPos n 0 q - (ringPos n 0 m + 1)
              < ringPos n 0 v - (ringPos n 0 m + 1) ↔ ringPos n 0 q < ringPos n 0 v := by omega
          simp [hiff]
        have hSlo_m : (∏ q ∈ S_lo, if ringPos n m q < ringPos n m v then kf q else kb q)
            = ∏ q ∈ S_lo, kb q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hql : ringPos n 0 q < ringPos n 0 m := (Finset.mem_filter.mp hq).2
          have hqle : ringPos n 0 q ≤ ringPos n 0 m := le_of_lt hql
          have hvlt : ringPos n 0 v ≤ n + 1 := Nat.lt_succ_iff.mp (ringPos_lt_card 0 v)
          rw [hposm_eq q, hposm_eq v]; simp only [hqle, hv, ↓reduceIte]
          have hnot_mv : ¬(ringPos n 0 q + (n + 1 - ringPos n 0 m)
              < ringPos n 0 v - (ringPos n 0 m + 1)) := by omega
          simp only [hnot_mv, ↓reduceIte]
        have hSlo_0 : (∏ q ∈ S_lo, if ringPos n 0 q < ringPos n 0 v then kf q else kb q)
            = ∏ q ∈ S_lo, kf q := by
          refine Finset.prod_congr rfl fun q hq => ?_
          have hql : ringPos n 0 q < ringPos n 0 m := (Finset.mem_filter.mp hq).2
          have hlt_0v : ringPos n 0 q < ringPos n 0 v := by omega
          simp only [hlt_0v, ↓reduceIte]
        simp only [h0_not_lt_v, hm_lt_v, ↓reduceIte]
        rw [hShi_same, hSlo_m, hSlo_0]
        dsimp only [cM]
        field_simp [ne_of_gt (hkf m), ne_of_gt (Finset.prod_pos fun q (_ : q ∈ S_lo) => hkf q)]
    have hw_pos : ∀ m' v, 0 < ringTreeWeight kf kb m' v := fun m' v => by
      unfold ringTreeWeight
      exact Finset.prod_pos fun q _ => by split_ifs <;> [exact hkf q; exact hkb q]
    have h0i := hw_pos 0 i
    have h0j := hw_pos 0 j
    have hcP_pos : 0 < cP := div_pos hnumP hdenP
    have hcM_pos : 0 < cM := div_pos hnumM hdenM
    rw [harc i, harc j]
    have h1_ge : Real.exp (-|F|) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [abs_nonneg F])
    have h1_le : 1 ≤ Real.exp |F| := Real.one_le_exp (abs_nonneg F)
    by_cases hi : ringPos n 0 i ≤ ringPos n 0 m <;> by_cases hj : ringPos n 0 j ≤ ringPos n 0 m
    · -- Both on low arc: ratio = 1
      simp only [hi, hj, ↓reduceIte]
      have heq : cP * ringTreeWeight kf kb 0 i * ringTreeWeight kf kb 0 j
          = ringTreeWeight kf kb 0 i * (cP * ringTreeWeight kf kb 0 j) := by ring
      rw [heq]
      have hp : 0 < ringTreeWeight kf kb 0 i * (cP * ringTreeWeight kf kb 0 j) := by positivity
      exact ⟨by nlinarith, by nlinarith⟩
    · -- i low, j high: ratio = cP / cM = Pf / Pb
      simp only [hi, hj, ↓reduceIte]
      have heq : cP * ringTreeWeight kf kb 0 i * ringTreeWeight kf kb 0 j
          = (Pf / Pb) * (ringTreeWeight kf kb 0 i * (cM * ringTreeWeight kf kb 0 j)) := by
        rw [← hc_ratio]; field_simp [ne_of_gt hcM_pos]
      rw [heq]
      have hp : 0 ≤ ringTreeWeight kf kb 0 i * (cM * ringTreeWeight kf kb 0 j) := by positivity
      exact ⟨mul_le_mul_of_nonneg_right hratio_lo hp, mul_le_mul_of_nonneg_right hratio_hi hp⟩
    · -- i high, j low: ratio = cM / cP = Pb / Pf
      simp only [hi, hj, ↓reduceIte]
      have heq : cM * ringTreeWeight kf kb 0 i * ringTreeWeight kf kb 0 j
          = (Pb / Pf) * (ringTreeWeight kf kb 0 i * (cP * ringTreeWeight kf kb 0 j)) := by
        have hinv : cM / cP = Pb / Pf := by rw [← inv_div cP cM, hc_ratio, inv_div]
        rw [← hinv]; field_simp [ne_of_gt hcP_pos]
      rw [heq]
      have hp : 0 ≤ ringTreeWeight kf kb 0 i * (cP * ringTreeWeight kf kb 0 j) := by positivity
      exact ⟨mul_le_mul_of_nonneg_right hinv_lo hp, mul_le_mul_of_nonneg_right hinv_hi hp⟩
    · -- Both on high arc: ratio = 1
      simp only [hi, hj, ↓reduceIte]
      have heq : cM * ringTreeWeight kf kb 0 i * ringTreeWeight kf kb 0 j
          = ringTreeWeight kf kb 0 i * (cM * ringTreeWeight kf kb 0 j) := by ring
      rw [heq]
      have hp : 0 < ringTreeWeight kf kb 0 i * (cM * ringTreeWeight kf kb 0 j) := by positivity
      exact ⟨by nlinarith, by nlinarith⟩
  -- Sum the pairwise inequalities over i ∈ A, j ∈ Aᶜ, m ∈ univ.erase 0!
  have hexp_lhs : a₁ * b₀ = ∑ i ∈ A, ∑ j ∈ Aᶜ, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0,
      ringTreeWeight kf kb m i * ringTreeWeight kf kb 0 j := by
    dsimp only [a₁, b₀]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_mul]
  have hexp_rhs : a₀ * b₁ = ∑ i ∈ A, ∑ j ∈ Aᶜ, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0,
      ringTreeWeight kf kb 0 i * ringTreeWeight kf kb m j := by
    dsimp only [a₀, b₁]
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.mul_sum]
  rw [hexp_lhs, hexp_rhs]
  constructor
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun m hm => (hpair_bounds m hm i j).1
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun m hm => (hpair_bounds m hm i j).2

/-- **Theorem 6c (End-to-end continuous-time Markov `N`-ring nonlinear response theorem)**:
On any continuous-time Markov `N`-ring (`N = n + 2`) with positive rates `(kf, kb)` and cycle
affinity `F = ln((∏ kf) / (∏ kb))`, scaling the symmetric barrier on edge `0` by any finite factor
`c > 0` (`kf'(0) = c kf(0)`, `kb'(0) = c kb(0)`) changes the steady-state occupancy `r_A` of every
non-trivial state subset `A` (`∅ ≠ A ≠ univ`) by at most the exact nonlinear odds-ratio ceiling and
two-tanh occupancy-shift ceiling:
1. `r_A' (1 - r_A) ≤ ((1 + u t) / (u + t))² r_A (1 - r_A')`,
2. `|r_A' - r_A| ≤ tanh(|ln c| / 4) * tanh(|F| / 4)`,
where `u = max (√c) (1 / √c)` and `t = exp(|F| / 2)`. -/
theorem ring_nonlinear_response {n : ℕ} {kf kb : Fin (n + 2) → ℝ} {c : ℝ}
    (hkf : ∀ r, 0 < kf r) (hkb : ∀ r, 0 < kb r) (hc : 0 < c)
    (A : Finset (Fin (n + 2))) (hA : A.Nonempty) (hAc : Aᶜ.Nonempty) :
    let kf' : Fin (n + 2) → ℝ := fun r => if r = 0 then c * kf 0 else kf r
    let kb' : Fin (n + 2) → ℝ := fun r => if r = 0 then c * kb 0 else kb r
    let Z := ∑ i : Fin (n + 2), ringSteadyWeight kf kb i
    let Z' := ∑ i : Fin (n + 2), ringSteadyWeight kf' kb' i
    let rA := (∑ i ∈ A, ringSteadyWeight kf kb i) / Z
    let rA' := (∑ i ∈ A, ringSteadyWeight kf' kb' i) / Z'
    let F := Real.log ((∏ r : Fin (n + 2), kf r) / (∏ r : Fin (n + 2), kb r))
    let u := max (Real.sqrt c) (1 / Real.sqrt c)
    let t := Real.exp (|F| / 2)
    rA' * (1 - rA) ≤ ((1 + u * t) / (u + t)) ^ 2 * (rA * (1 - rA'))
      ∧ |rA' - rA| ≤ Real.tanh (|Real.log c| / 4) * Real.tanh (|F| / 4) := by
  intro kf' kb' Z Z' rA rA' F u t
  let a₀ := ∑ i ∈ A, ringTreeWeight kf kb 0 i
  let b₀ := ∑ i ∈ Aᶜ, ringTreeWeight kf kb 0 i
  let a₁ := ∑ i ∈ A, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m i
  let b₁ := ∑ i ∈ Aᶜ, ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m i
  have htw_pos : ∀ m i, 0 < ringTreeWeight kf kb m i := fun m i => by
    unfold ringTreeWeight
    exact Finset.prod_pos fun r _ => by split_ifs <;> [exact hkf r; exact hkb r]
  have h_erase_ne : ((Finset.univ : Finset (Fin (n + 2))).erase 0).Nonempty := by
    refine ⟨1, Finset.mem_erase.mpr ⟨?_, Finset.mem_univ _⟩⟩
    intro h
    have hval := congrArg Fin.val h
    simp at hval
  have ha₀ : 0 < a₀ := Finset.sum_pos (fun i _ => htw_pos 0 i) hA
  have hb₀ : 0 < b₀ := Finset.sum_pos (fun i _ => htw_pos 0 i) hAc
  have ha₁ : 0 < a₁ :=
    Finset.sum_pos (fun i _ => Finset.sum_pos (fun m _ => htw_pos m i) h_erase_ne) hA
  have hb₁ : 0 < b₁ :=
    Finset.sum_pos (fun i _ => Finset.sum_pos (fun m _ => htw_pos m i) h_erase_ne) hAc
  -- Show scaling edge 0 by c scales ringTreeWeight m i by 1 (if m = 0) or c (if m ≠ 0)
  have htw'_0 : ∀ i, ringTreeWeight kf' kb' 0 i = ringTreeWeight kf kb 0 i := by
    intro i; unfold ringTreeWeight
    refine Finset.prod_congr rfl fun r hr => ?_
    have hr0 : r ≠ 0 := (Finset.mem_erase.mp hr).1
    dsimp only [kf', kb']; simp only [hr0, ↓reduceIte]
  have htw'_ne : ∀ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ∀ i,
      ringTreeWeight kf' kb' m i = c * ringTreeWeight kf kb m i := by
    intro m hm i
    have hm0 : m ≠ 0 := (Finset.mem_erase.mp hm).1
    have h0_mem : (0 : Fin (n + 2)) ∈ (Finset.univ : Finset (Fin (n + 2))).erase m :=
      Finset.mem_erase.mpr ⟨hm0.symm, Finset.mem_univ _⟩
    unfold ringTreeWeight
    rw [← Finset.mul_prod_erase _ _ h0_mem, ← Finset.mul_prod_erase _ _ h0_mem]
    have hrest :
        (∏ r ∈ ((Finset.univ : Finset (Fin (n + 2))).erase m).erase 0,
            if ringPos n m r < ringPos n m i then kf' r else kb' r)
          = ∏ r ∈ ((Finset.univ : Finset (Fin (n + 2))).erase m).erase 0,
            if ringPos n m r < ringPos n m i then kf r else kb r := by
      refine Finset.prod_congr rfl fun r hr => ?_
      have hr0 : r ≠ 0 := (Finset.mem_erase.mp hr).1
      dsimp only [kf', kb']; simp only [hr0, ↓reduceIte]
    rw [hrest]
    dsimp only [kf', kb']
    simp only [↓reduceIte]
    split_ifs <;> ring
  have hsw_decomp : ∀ i, ringSteadyWeight kf kb i =
      ringTreeWeight kf kb 0 i
      + ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m i := by
    intro i; unfold ringSteadyWeight
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : Fin (n + 2)))]
  have hsw'_decomp : ∀ i, ringSteadyWeight kf' kb' i =
      ringTreeWeight kf kb 0 i
      + c * ∑ m ∈ (Finset.univ : Finset (Fin (n + 2))).erase 0, ringTreeWeight kf kb m i := by
    intro i; unfold ringSteadyWeight
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : Fin (n + 2))), htw'_0 i, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun m hm => htw'_ne m hm i
  -- Identify rA = rank1Resp a₀ b₀ a₁ b₁ 1 and rA' = rank1Resp a₀ b₀ a₁ b₁ (c * 1)
  have hsum_A : ∑ i ∈ A, ringSteadyWeight kf kb i = a₀ + a₁ := by
    simp_rw [hsw_decomp]; rw [Finset.sum_add_distrib]
  have hsum_Ac : ∑ i ∈ Aᶜ, ringSteadyWeight kf kb i = b₀ + b₁ := by
    simp_rw [hsw_decomp]; rw [Finset.sum_add_distrib]
  have hsum_A' : ∑ i ∈ A, ringSteadyWeight kf' kb' i = a₀ + a₁ * c := by
    simp_rw [hsw'_decomp]; rw [Finset.sum_add_distrib, ← Finset.mul_sum]; ring
  have hsum_Ac' : ∑ i ∈ Aᶜ, ringSteadyWeight kf' kb' i = b₀ + b₁ * c := by
    simp_rw [hsw'_decomp]; rw [Finset.sum_add_distrib, ← Finset.mul_sum]; ring
  have hZ : Z = (a₀ + b₀) + (a₁ + b₁) * 1 := by
    dsimp only [Z]
    rw [← Finset.sum_add_sum_compl A, hsum_A, hsum_Ac]; ring
  have hZ' : Z' = (a₀ + b₀) + (a₁ + b₁) * (c * 1) := by
    dsimp only [Z']
    rw [← Finset.sum_add_sum_compl A, hsum_A', hsum_Ac']; ring
  have hrA_eq : rA = rank1Resp a₀ b₀ a₁ b₁ 1 := by
    dsimp only [rA]; unfold rank1Resp; rw [hsum_A, hZ]; ring
  have hrA'_eq : rA' = rank1Resp a₀ b₀ a₁ b₁ (c * 1) := by
    dsimp only [rA']; unfold rank1Resp; rw [hsum_A', hZ']; ring
  have haff := ring_cycle_affinity_ratio hkf hkb A
  rw [hrA_eq, hrA'_eq]
  exact ⟨nonlinear_odds_ratio_bound ha₀ hb₀ ha₁ hb₁ one_pos hc (abs_nonneg F) haff.1 haff.2,
         nonlinear_occupancy_shift ha₀ hb₀ ha₁ hb₁ one_pos hc (abs_nonneg F) haff.1 haff.2⟩

end Solved.Biophysics.Noneq

