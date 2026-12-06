import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Turing Diffusion-Driven Instability and Fisher-KPP Wave-Speed Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for 2-species homogeneous
stability, equal-diffusivity impossibility of Turing patterns, exact Turing
onset threshold and critical wavenumber, and Fisher-KPP minimum traveling
wave speed.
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

/-- Theorem 3 (Exact Turing Bifurcation Threshold):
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
`q_c = (Dv * a + Du * d) / (2 Du Dv) > 0` uniquely minimizes `turingDet` via
exact completing the square `h(q) = h(q_c) + Du Dv (q - q_c)^2`. -/
theorem turing_crit_wavenum (Du Dv a b c d q : ℝ)
    (hDu : 0 < Du) (hDv : 0 < Dv) (hS : 0 < Dv * a + Du * d) :
    let qc := (Dv * a + Du * d) / (2 * Du * Dv)
    (0 < qc) ∧
    (turingDet Du Dv a b c d q =
      turingDet Du Dv a b c d qc + Du * Dv * (q - qc) ^ 2) ∧
    (turingDet Du Dv a b c d qc ≤ turingDet Du Dv a b c d q) := by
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
  exact ⟨hqc, hid, hle⟩

/-- Theorem 5 (Fisher-KPP Minimum Traveling Wave Speed):
For `D > 0, r > 0, c > 0`, non-oscillatory real decay (`c^2 - 4 D r ≥ 0`) holds
iff `c ≥ 2 √(D r)`. At the threshold `c* = 2 √(D r)`, the double root
`λ* = -√(r / D) < 0` solves `D λ^2 + c* λ + r = 0`, and `c*` increases strictly
in both `D` and `r`. -/
theorem fisher_kpp_min_speed (D D2 r r2 c : ℝ)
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

end Formal.Biophysics.TuringFisher
