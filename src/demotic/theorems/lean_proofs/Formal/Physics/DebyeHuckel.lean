import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Debye-Huckel Electrostatic Screening, Cutoff Tails, and Manning Condensation

Kernel-checked Lean 4.34.1 / Mathlib theorems for Yukawa electrostatic screening,
inverse-square-root Debye length scaling, cutoff truncation error ceilings,
ionic-strength binding attenuation, and Manning counterion condensation walls.
-/

namespace Formal.Physics.DebyeHuckel

/-- Theorem 1 (Strict Yukawa Screening Attenuation):
For positive inverse Debye length `κ > 0` and separation `r > 0`, the Yukawa
factor `exp(-κ r)` lies strictly in `(0, 1)`, strictly attenuating Coulomb
magnitude for nonzero charges and decreasing strictly in both `κ` and `r`. -/
theorem yukawa_screen_strict (k1 k2 r1 r2 q : ℝ)
    (hk1 : 0 < k1) (hk12 : k1 < k2) (hr1 : 0 < r1) (hr12 : r1 < r2) (hq : q ≠ 0) :
    (0 < Real.exp (-k1 * r1) ∧ Real.exp (-k1 * r1) < 1) ∧
    (|q| * (Real.exp (-k1 * r1) / r1) < |q| / r1) ∧
    (Real.exp (-k2 * r1) / r1 < Real.exp (-k1 * r1) / r1) ∧
    (Real.exp (-k1 * r2) / r2 < Real.exp (-k1 * r1) / r1) := by
  have he_pos : 0 < Real.exp (-k1 * r1) := Real.exp_pos _
  have he_lt1 : Real.exp (-k1 * r1) < 1 := by
    rw [Real.exp_lt_one_iff]
    nlinarith
  have hq_pos : 0 < |q| := abs_pos.mpr hq
  have hr2 : 0 < r2 := lt_trans hr1 hr12
  have hq_atten : |q| * (Real.exp (-k1 * r1) / r1) < |q| / r1 := by
    have h1 : Real.exp (-k1 * r1) / r1 < 1 / r1 := div_lt_div_of_pos_right he_lt1 hr1
    calc |q| * (Real.exp (-k1 * r1) / r1) < |q| * (1 / r1) := mul_lt_mul_of_pos_left h1 hq_pos
      _ = |q| / r1 := by ring
  have hk_dec : Real.exp (-k2 * r1) / r1 < Real.exp (-k1 * r1) / r1 := by
    apply div_lt_div_of_pos_right _ hr1
    exact Real.exp_lt_exp.mpr (by nlinarith)
  have hr_dec : Real.exp (-k1 * r2) / r2 < Real.exp (-k1 * r1) / r1 := by
    have hnum : Real.exp (-k1 * r2) < Real.exp (-k1 * r1) := Real.exp_lt_exp.mpr (by nlinarith)
    calc Real.exp (-k1 * r2) / r2
        < Real.exp (-k1 * r1) / r2 := div_lt_div_of_pos_right hnum hr2
      _ < Real.exp (-k1 * r1) / r1 := div_lt_div_of_pos_left he_pos hr1 hr12
  exact ⟨⟨he_pos, he_lt1⟩, hq_atten, hk_dec, hr_dec⟩

/-- Theorem 2 (Inverse-Square-Root Debye Length Scaling):
With `λ_D(C, I) = C / √I` (`C > 0, I > 0`), quadrupling ionic strength halves
the Debye length, `λ_D` decreases strictly with `I`, and `λ_D^2 * I = C^2`. -/
theorem debye_len_inv_sqrt (C I1 I2 : ℝ)
    (hC : 0 < C) (hI1 : 0 < I1) (h12 : I1 < I2) :
    (C / Real.sqrt (4 * I1) = (C / Real.sqrt I1) / 2) ∧
    (C / Real.sqrt I2 < C / Real.sqrt I1) ∧
    ((C / Real.sqrt I1) ^ 2 * I1 = C ^ 2) := by
  have hs1 : 0 < Real.sqrt I1 := Real.sqrt_pos.mpr hI1
  have hs12 : Real.sqrt I1 < Real.sqrt I2 := Real.sqrt_lt_sqrt (le_of_lt hI1) h12
  have hquad : C / Real.sqrt (4 * I1) = (C / Real.sqrt I1) / 2 := by
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4),
        show Real.sqrt 4 = 2 by norm_num]
    field_simp [ne_of_gt hs1]
  have hsq : (C / Real.sqrt I1) ^ 2 * I1 = C ^ 2 := by
    rw [div_pow, Real.sq_sqrt (le_of_lt hI1)]
    field_simp [ne_of_gt hI1]
  exact ⟨hquad, div_lt_div_of_pos_left hC hs1 hs12, hsq⟩

/-- Theorem 3 (Electrostatic Cutoff Truncation Tail Bound):
For any `κ > 0` and radial cutoff `0 < r_c ≤ r`, the omitted screened potential
satisfies `|q| exp(-κ r) / r ≤ |q| exp(-κ r_c) / r_c`. -/
theorem cutoff_trunc_bound (k rc r q : ℝ)
    (hk : 0 < k) (hrc : 0 < rc) (hr : rc ≤ r) :
    |q| * (Real.exp (-k * r) / r) ≤ |q| * (Real.exp (-k * rc) / rc) := by
  have hr_pos : 0 < r := lt_of_lt_of_le hrc hr
  have h1 : Real.exp (-k * r) ≤ Real.exp (-k * rc) := Real.exp_le_exp.mpr (by nlinarith)
  have h2 : Real.exp (-k * r) / r ≤ Real.exp (-k * rc) / rc :=
    le_trans (div_le_div_of_nonneg_right h1 (le_of_lt hr_pos))
             (div_le_div_of_nonneg_left (le_of_lt (Real.exp_pos _)) hrc hr)
  exact mul_le_mul_of_nonneg_left h2 (abs_nonneg q)

/-- Theorem 4 (Ionic-Strength Attenuation of Electrostatic Binding):
For an attractive electrostatic interaction `U(κ) = -A exp(-κ r) / r` (`A, r > 0`),
increasing screening `0 < κ₁ < κ₂` strictly weakens binding (`U(κ₁) < U(κ₂) < 0`)
with exact penalty `U(κ₂) - U(κ₁) = (A / r) (exp(-κ₁ r) - exp(-κ₂ r)) > 0`. -/
theorem salt_binding_atten (A r k1 k2 : ℝ)
    (hA : 0 < A) (hr : 0 < r) (hk12 : k1 < k2) :
    (-A * Real.exp (-k1 * r) / r < -A * Real.exp (-k2 * r) / r) ∧
    (-A * Real.exp (-k2 * r) / r < 0) ∧
    ((-A * Real.exp (-k2 * r) / r) - (-A * Real.exp (-k1 * r) / r) =
      (A / r) * (Real.exp (-k1 * r) - Real.exp (-k2 * r))) := by
  have he : Real.exp (-k2 * r) < Real.exp (-k1 * r) := Real.exp_lt_exp.mpr (by nlinarith)
  have h1 : -A * Real.exp (-k1 * r) / r < -A * Real.exp (-k2 * r) / r := by
    apply div_lt_div_of_pos_right _ hr
    nlinarith
  have h2 : -A * Real.exp (-k2 * r) / r < 0 := by
    apply div_neg_of_neg_of_pos _ hr
    nlinarith [Real.exp_pos (-k2 * r)]
  refine ⟨h1, h2, ?_⟩
  ring

/-- Theorem 5 (Manning Counterion Condensation Threshold):
With dimensionless linear charge density `ξ = ℓ_B / b` (`ℓ_B > 0, b > 0`),
condensation occurs iff `b < ℓ_B`; whenever `ξ > 1`, the condensed fraction
`θ_c = 1 - 1 / ξ` lies in `(0, 1)` and reduces effective charge to `1 / ξ < 1`. -/
theorem manning_condens_wall (lB b : ℝ) (_hlB : 0 < lB) (hb : 0 < b) :
    let xi := lB / b
    (1 < xi ↔ b < lB) ∧
    (1 < xi → 0 < 1 - 1 / xi ∧ 1 - 1 / xi < 1 ∧ 1 / xi < 1) := by
  dsimp only
  have hiff : 1 < lB / b ↔ b < lB := by rw [one_lt_div hb]
  refine ⟨hiff, ?_⟩
  intro hxi
  have hxi_pos : 0 < lB / b := lt_trans zero_lt_one hxi
  have hinv_pos : 0 < 1 / (lB / b) := div_pos one_pos hxi_pos
  have hinv_lt1 : 1 / (lB / b) < 1 := (div_lt_one hxi_pos).mpr hxi
  exact ⟨by linarith, by linarith, hinv_lt1⟩

end Formal.Physics.DebyeHuckel
