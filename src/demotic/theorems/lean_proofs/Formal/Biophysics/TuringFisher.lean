import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
# Turing Diffusion-Driven Instability and Fisher-KPP Wave-Speed Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for 2-species homogeneous
stability, equal-diffusivity impossibility of Turing patterns, the Turing onset
threshold and critical wavenumber, a positive-eigenvalue statement, and the linear
(exponential-profile) criterion for the Fisher-KPP spreading speed. Existence of
nonlinear KPP fronts is not formalized.
-/

namespace Formal.Biophysics.TuringFisher

/-- Diffused 2x2 Jacobian determinant polynomial in squared wavenumber `q = k^2`. -/
def turingDet (Du Dv a b c d q : ℝ) : ℝ :=
  Du * Dv * q ^ 2 - (Dv * a + Du * d) * q + (a * d - b * c)

/-- Theorem 1 (Homogeneous Equilibrium Real-Eigenvalue Exclusion):
For a 2x2 Jacobian with `tr = a + d < 0` and `det = a d - b c > 0`, the
characteristic polynomial `λ^2 - (a + d) λ + det` is strictly positive for all
`λ ≥ 0`, ruling out any nonnegative real eigenvalue. -/
theorem homog_stab_trace_det (a b c d lam : ℝ)
    (htr : a + d < 0) (hdet : 0 < a * d - b * c) (hlam : 0 ≤ lam) :
    0 < lam ^ 2 - (a + d) * lam + (a * d - b * c) := by
  nlinarith [sq_nonneg lam]

/-- Theorem 2 (Equal-Diffusivity Impossibility of Turing Instability):
When `Du = Dv = D ≥ 0`, a homogeneously stable reaction (`a + d < 0`,
`a d - b c > 0`) remains stable (`tr_k < 0` and `det_k > 0`) for every squared
wavenumber `q ≥ 0`. -/
theorem equal_diff_no_turing (D a b c d q : ℝ)
    (hD : 0 ≤ D) (htr : a + d < 0) (hdet : 0 < a * d - b * c) (hq : 0 ≤ q) :
    ((a - D * q) + (d - D * q) < 0) ∧
    (0 < turingDet D D a b c d q) := by
  unfold turingDet
  have h1 : (a - D * q) + (d - D * q) < 0 := by nlinarith
  have h2 : 0 < D * D * q ^ 2 - (D * a + D * d) * q + (a * d - b * c) := by
    have hfac : D * D * q ^ 2 - (D * a + D * d) * q + (a * d - b * c) =
        (D * q) ^ 2 + (-(a + d)) * (D * q) + (a * d - b * c) := by ring
    rw [hfac]
    have hDq : 0 ≤ D * q := mul_nonneg hD hq
    nlinarith [sq_nonneg (D * q)]
  exact ⟨h1, h2⟩

/-- Theorem 3 (Turing onset threshold):
For `Du, Dv > 0` and `det J = a d - b c > 0`, there exists a positive squared
wavenumber `q > 0` with `turingDet < 0` if and only if
`Dv * a + Du * d > 2 * √(Du * Dv * det J)`. -/
theorem turing_onset_thresh (Du Dv a b c d : ℝ)
    (hDu : 0 < Du) (hDv : 0 < Dv) (hdet : 0 < a * d - b * c) :
    (∃ q : ℝ, 0 < q ∧ turingDet Du Dv a b c d q < 0) ↔
      2 * Real.sqrt (Du * Dv * (a * d - b * c)) < Dv * a + Du * d := by
  set S := Dv * a + Du * d
  set Dp := Du * Dv
  set detJ := a * d - b * c
  have hDp : 0 < Dp := mul_pos hDu hDv
  have hprod : 0 < Dp * detJ := mul_pos hDp hdet
  constructor
  · rintro ⟨q, hq, hneg⟩
    unfold turingDet at hneg
    have hSpos : 0 < S := by
      have : 0 < Dp * q ^ 2 + detJ := by nlinarith [sq_pos_of_pos hq]
      nlinarith
    have hdisc : 4 * (Dp * detJ) < S ^ 2 := by
      have hsq : 0 ≤ (2 * Dp * q - S) ^ 2 := sq_nonneg _
      nlinarith
    have hrt : 2 * Real.sqrt (Dp * detJ) = Real.sqrt (4 * (Dp * detJ)) := by
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show Real.sqrt 4 = 2 by norm_num]
    rw [hrt]
    exact Real.sqrt_lt' hSpos |>.mpr hdisc
  · intro hgt
    have hSpos : 0 < S := lt_of_le_of_lt (by positivity) hgt
    have hrt : 2 * Real.sqrt (Dp * detJ) = Real.sqrt (4 * (Dp * detJ)) := by
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show Real.sqrt 4 = 2 by norm_num]
    rw [hrt] at hgt
    have hdisc : 4 * (Dp * detJ) < S ^ 2 := (Real.sqrt_lt' hSpos).mp hgt
    refine ⟨S / (2 * Dp), div_pos hSpos (by linarith), ?_⟩
    unfold turingDet
    have hcalc : Du * Dv * (S / (2 * Dp)) ^ 2 - (Dv * a + Du * d) * (S / (2 * Dp)) +
        (a * d - b * c) = (4 * (Dp * detJ) - S ^ 2) / (4 * Dp) := by
      dsimp only [S, Dp, detJ]
      field_simp [ne_of_gt hDu, ne_of_gt hDv]
      ring
    rw [hcalc]
    exact div_neg_of_neg_of_pos (by linarith) (by linarith)

/-- Theorem 4 (Critical Turing Wavenumber Global Minimum):
Whenever `Dv * a + Du * d > 0` and `Du, Dv > 0`, the critical squared wavenumber
`q_c = (Dv * a + Du * d) / (2 Du Dv) > 0` minimizes `turingDet` over all real `q`
(completing the square `h(q) = h(q_c) + Du Dv (q - q_c)^2`), strictly for every `q ≠ q_c`,
so `q_c` is the unique minimizer. -/
theorem turing_crit_wavenum (Du Dv a b c d q : ℝ)
    (hDu : 0 < Du) (hDv : 0 < Dv) (hS : 0 < Dv * a + Du * d) :
    let qc := (Dv * a + Du * d) / (2 * Du * Dv)
    (0 < qc) ∧
    (turingDet Du Dv a b c d q =
      turingDet Du Dv a b c d qc + Du * Dv * (q - qc) ^ 2) ∧
    (turingDet Du Dv a b c d qc ≤ turingDet Du Dv a b c d q) ∧
    (q ≠ qc → turingDet Du Dv a b c d qc < turingDet Du Dv a b c d q) := by
  dsimp only
  set qc := (Dv * a + Du * d) / (2 * Du * Dv)
  have hqc : 0 < qc := div_pos hS (by positivity)
  have hid : turingDet Du Dv a b c d q =
      turingDet Du Dv a b c d qc + Du * Dv * (q - qc) ^ 2 := by
    unfold turingDet
    dsimp only [qc]
    field_simp [ne_of_gt hDu, ne_of_gt hDv]
    ring
  have hle : turingDet Du Dv a b c d qc ≤ turingDet Du Dv a b c d q := by
    rw [hid]
    nlinarith [mul_pos hDu hDv, sq_nonneg (q - qc)]
  have hstrict : q ≠ qc → turingDet Du Dv a b c d qc < turingDet Du Dv a b c d q := by
    intro hne
    rw [hid]
    have : 0 < (q - qc) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    nlinarith [mul_pos hDu hDv]
  exact ⟨hqc, hid, hle, hstrict⟩

/-- Discriminant and monotonicity algebra for the Fisher-KPP linearization.
For `D > 0, r > 0, c > 0`, the quadratic `D λ^2 + c λ + r` has a nonnegative
discriminant `c^2 - 4 D r` iff `c ≥ 2 √(D r)`; at `c* = 2 √(D r)` the double root is
`λ* = -√(r / D) < 0`; and `c*` is strictly increasing in `D` and in `r`.
This is only the algebra of the quadratic. It says nothing about travelling-wave
solutions: see `kpp_positive_decay_rate_iff` for the statement about the PDE. -/
theorem kpp_discriminant_double_root (D D2 r r2 c : ℝ)
    (hD : 0 < D) (hr : 0 < r) (hc : 0 < c) (hD12 : D < D2) (hr12 : r < r2) :
    (0 ≤ c ^ 2 - 4 * D * r ↔ 2 * Real.sqrt (D * r) ≤ c) ∧
    (let cstar := 2 * Real.sqrt (D * r)
     let lam := -Real.sqrt (r / D)
     lam < 0 ∧ D * lam ^ 2 + cstar * lam + r = 0) ∧
    (2 * Real.sqrt (D * r) < 2 * Real.sqrt (D2 * r)) ∧
    (2 * Real.sqrt (D * r) < 2 * Real.sqrt (D * r2)) := by
  have hDr : 0 < D * r := mul_pos hD hr
  have hiff : 0 ≤ c ^ 2 - 4 * D * r ↔ 2 * Real.sqrt (D * r) ≤ c := by
    have hrt : 2 * Real.sqrt (D * r) = Real.sqrt (4 * D * r) := by
      have : 4 * D * r = 4 * (D * r) := by ring
      rw [this, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show Real.sqrt 4 = 2 by norm_num]
    rw [hrt, Real.sqrt_le_left (le_of_lt hc)]
    constructor <;> intro h <;> linarith
  have hroot : -Real.sqrt (r / D) < 0 ∧
      D * (-Real.sqrt (r / D)) ^ 2 + (2 * Real.sqrt (D * r)) * (-Real.sqrt (r / D)) + r = 0 := by
    refine ⟨neg_lt_zero.mpr (Real.sqrt_pos.mpr (div_pos hr hD)), ?_⟩
    rw [neg_sq, Real.sq_sqrt (le_of_lt (div_pos hr hD))]
    have hmul : Real.sqrt (D * r) * Real.sqrt (r / D) = r := by
      rw [← Real.sqrt_mul (le_of_lt hDr)]
      have hsimp : D * r * (r / D) = r ^ 2 := by
        field_simp [ne_of_gt hD]
      rw [hsimp, Real.sqrt_sq (le_of_lt hr)]
    have hcancel : D * (r / D) = r := mul_div_cancel₀ r (ne_of_gt hD)
    nlinarith
  have hincD : 2 * Real.sqrt (D * r) < 2 * Real.sqrt (D2 * r) := by
    have := Real.sqrt_lt_sqrt (le_of_lt hDr) (mul_lt_mul_of_pos_right hD12 hr)
    linarith
  have hincr : 2 * Real.sqrt (D * r) < 2 * Real.sqrt (D * r2) := by
    have := Real.sqrt_lt_sqrt (le_of_lt hDr) (mul_lt_mul_of_pos_left hr12 hD)
    linarith
  exact ⟨hiff, hroot, hincD, hincr⟩

/-- Exponential travelling profiles of the linearized Fisher-KPP equation
`u_t = D u_xx + r u`. For `u(t, x) = exp (-lam (x - c t))` the derivatives are
computed explicitly (`u_t = lam c u`, `u_x = -lam u`, `u_xx = lam^2 u`) and the residual
`u_t - D u_xx - r u` equals `(lam c - D lam^2 - r) u`. Since `u > 0`, `u` solves the
linearized PDE at a point iff `D lam^2 - c lam + r = 0`. -/
theorem kpp_exp_profile_residual (D r c lam t x : ℝ) :
    HasDerivAt (fun τ : ℝ => Real.exp (-lam * (x - c * τ)))
      (lam * c * Real.exp (-lam * (x - c * t))) t ∧
    HasDerivAt (fun ξ : ℝ => Real.exp (-lam * (ξ - c * t)))
      (-lam * Real.exp (-lam * (x - c * t))) x ∧
    HasDerivAt (fun ξ : ℝ => -lam * Real.exp (-lam * (ξ - c * t)))
      (lam ^ 2 * Real.exp (-lam * (x - c * t))) x ∧
    (lam * c * Real.exp (-lam * (x - c * t))
        - D * (lam ^ 2 * Real.exp (-lam * (x - c * t)))
        - r * Real.exp (-lam * (x - c * t)) =
      (lam * c - D * lam ^ 2 - r) * Real.exp (-lam * (x - c * t))) := by
  have hx : HasDerivAt (fun ξ : ℝ => -lam * (ξ - c * t)) (-lam) x := by
    have := ((hasDerivAt_id x).sub_const (c * t)).const_mul (-lam)
    simpa using this
  refine ⟨?_, ?_, ?_, by ring⟩
  · have h1 : HasDerivAt (fun τ : ℝ => -lam * (x - c * τ)) (lam * c) t := by
      have := (((hasDerivAt_id t).const_mul c).const_sub x).const_mul (-lam)
      convert this using 1
      · simp
      · ring
    simpa [mul_comm] using h1.exp
  · simpa [mul_comm] using hx.exp
  · have h2 := hx.exp.const_mul (-lam)
    convert h2 using 1
    ring

/-- Linear spreading-speed criterion for Fisher-KPP (linear analysis only).
For `D > 0`, `r > 0` and any real `c`, the equation `D lam^2 - c lam + r = 0` has a real
root `lam > 0` (equivalently, `exp (-lam (x - c t))` is a positive decaying exponential
solution of `u_t = D u_xx + r u`, by `kpp_exp_profile_residual`) iff `c ≥ 2 √(D r)`.
For `c < 2 √(D r)` there is no such real root. This is the linear criterion behind
the Fisher (1937) and Kolmogorov-Petrovsky-Piskunov (1937) minimal speed. It does not
assert the existence of a nonlinear front of `u_t = D u_xx + r u (1 - u)`. -/
theorem kpp_positive_decay_rate_iff (D r c : ℝ) (hD : 0 < D) (hr : 0 < r) :
    (∃ lam : ℝ, 0 < lam ∧ D * lam ^ 2 - c * lam + r = 0) ↔ 2 * Real.sqrt (D * r) ≤ c := by
  have hDr : 0 < D * r := mul_pos hD hr
  have hs : Real.sqrt (D * r) ^ 2 = D * r := Real.sq_sqrt hDr.le
  have hspos : 0 < Real.sqrt (D * r) := Real.sqrt_pos.mpr hDr
  constructor
  · rintro ⟨lam, hl, hroot⟩
    have key : 2 * Real.sqrt (D * r) * lam ≤ c * lam := by
      have h2 : D * (D * lam ^ 2 + r - 2 * Real.sqrt (D * r) * lam) =
          (D * lam - Real.sqrt (D * r)) ^ 2 := by
        nlinarith [hs]
      have h3 : 0 ≤ D * (D * lam ^ 2 + r - 2 * Real.sqrt (D * r) * lam) := by
        rw [h2]; exact sq_nonneg _
      have h4 : 0 ≤ D * lam ^ 2 + r - 2 * Real.sqrt (D * r) * lam :=
        nonneg_of_mul_nonneg_right h3 hD
      linarith
    exact le_of_mul_le_mul_right key hl
  · intro hc
    have hcpos : 0 < c := lt_of_lt_of_le (by positivity) hc
    have hdisc : 0 ≤ c ^ 2 - 4 * D * r := by nlinarith [hs]
    have hw2 : Real.sqrt (c ^ 2 - 4 * D * r) ^ 2 = c ^ 2 - 4 * D * r := Real.sq_sqrt hdisc
    have hw0 : 0 ≤ Real.sqrt (c ^ 2 - 4 * D * r) := Real.sqrt_nonneg _
    generalize Real.sqrt (c ^ 2 - 4 * D * r) = w at hw2 hw0
    refine ⟨(c + w) / (2 * D), div_pos (by linarith) (by positivity), ?_⟩
    field_simp
    linear_combination hw2

/-- The minimum of `(D lam^2 + r) / lam` over `lam > 0` equals `2 √(D r)` and is attained
exactly at `lam = √(r / D)`: for every `lam > 0`,
`2 √(D r) ≤ (D lam^2 + r) / lam`, with equality iff `lam = √(r / D)`.
Here `(D lam^2 + r) / lam` is the speed `c` for which `exp (-lam (x - c t))` solves the
linearized equation. -/
theorem kpp_speed_min_over_decay_rates (D r lam : ℝ) (hD : 0 < D) (hr : 0 < r) (hl : 0 < lam) :
    2 * Real.sqrt (D * r) ≤ (D * lam ^ 2 + r) / lam ∧
    (2 * Real.sqrt (D * r) = (D * lam ^ 2 + r) / lam ↔ lam = Real.sqrt (r / D)) := by
  have hs2 : Real.sqrt (r / D) ^ 2 = r / D := Real.sq_sqrt (div_pos hr hD).le
  have hmul : Real.sqrt (D * r) = D * Real.sqrt (r / D) := by
    have h0 : 0 ≤ D * Real.sqrt (r / D) := by positivity
    have : (D * Real.sqrt (r / D)) ^ 2 = D * r := by
      rw [mul_pow, hs2]; field_simp
    rw [← Real.sqrt_sq h0, this]
  have hid : (D * lam ^ 2 + r) / lam - 2 * Real.sqrt (D * r) =
      D * (lam - Real.sqrt (r / D)) ^ 2 / lam := by
    have hr' : D * Real.sqrt (r / D) ^ 2 = r := by rw [hs2]; field_simp
    rw [hmul, eq_div_iff hl.ne', sub_mul, div_mul_cancel₀ _ hl.ne']
    linear_combination (-1) * hr'
  refine ⟨?_, ?_⟩
  · have : 0 ≤ D * (lam - Real.sqrt (r / D)) ^ 2 / lam := by positivity
    linarith
  · constructor
    · intro h
      have h0 : D * (lam - Real.sqrt (r / D)) ^ 2 / lam = 0 := by linarith
      have h1 : D * (lam - Real.sqrt (r / D)) ^ 2 = 0 := by
        rcases div_eq_zero_iff.mp h0 with h | h
        · exact h
        · exact absurd h hl.ne'
      have h2 : (lam - Real.sqrt (r / D)) ^ 2 = 0 := by
        rcases mul_eq_zero.mp h1 with h | h
        · exact absurd h hD.ne'
        · exact h
      have := (pow_eq_zero_iff two_ne_zero).mp h2
      linarith
    · intro h
      subst h
      have : D * (Real.sqrt (r / D) - Real.sqrt (r / D)) ^ 2 / Real.sqrt (r / D) = 0 := by simp
      linarith

/-- Characteristic-polynomial form of a Turing instability. The diffused Jacobian
`[[a - Du q, b], [c, d - Dv q]]` has determinant `turingDet Du Dv a b c d q`; if that
is negative, its characteristic polynomial `λ^2 - tr λ + det` has a root `λ > 0`. -/
theorem turing_negative_det_positive_eigenvalue (Du Dv a b c d q : ℝ)
    (hneg : turingDet Du Dv a b c d q < 0) :
    (a - Du * q) * (d - Dv * q) - b * c = turingDet Du Dv a b c d q ∧
    ∃ lam : ℝ, 0 < lam ∧
      lam ^ 2 - ((a - Du * q) + (d - Dv * q)) * lam + turingDet Du Dv a b c d q = 0 := by
  have hdet : (a - Du * q) * (d - Dv * q) - b * c = turingDet Du Dv a b c d q := by
    unfold turingDet; ring
  refine ⟨hdet, ?_⟩
  have hdisc : 0 ≤ ((a - Du * q) + (d - Dv * q)) ^ 2 - 4 * turingDet Du Dv a b c d q := by
    nlinarith [sq_nonneg ((a - Du * q) + (d - Dv * q))]
  have hw2 : Real.sqrt (((a - Du * q) + (d - Dv * q)) ^ 2 - 4 * turingDet Du Dv a b c d q) ^ 2 =
      ((a - Du * q) + (d - Dv * q)) ^ 2 - 4 * turingDet Du Dv a b c d q := Real.sq_sqrt hdisc
  have hw0 : 0 ≤ Real.sqrt (((a - Du * q) + (d - Dv * q)) ^ 2 -
      4 * turingDet Du Dv a b c d q) := Real.sqrt_nonneg _
  generalize Real.sqrt (((a - Du * q) + (d - Dv * q)) ^ 2 - 4 * turingDet Du Dv a b c d q) = w
    at hw2 hw0
  generalize (a - Du * q) + (d - Dv * q) = tr at hw2 ⊢
  generalize turingDet Du Dv a b c d q = det at hw2 hneg ⊢
  have hwgt : |tr| < w := by
    apply abs_lt_of_sq_lt_sq _ hw0
    nlinarith
  refine ⟨(tr + w) / 2, ?_, ?_⟩
  · have := neg_abs_le tr
    linarith
  · nlinarith [hw2]

end Formal.Biophysics.TuringFisher
