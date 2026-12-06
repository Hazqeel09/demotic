import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Debye–Hückel screened potential: radial linearised Poisson–Boltzmann equation

Modelling assumptions (cited, not formalized): the mean-field Poisson–Boltzmann equation
`∇²φ = -(ρ_fixed)/ε - (1/ε) ∑ q_i n_i exp(-q_i φ/(kT))`, its linearisation (small `q φ/kT`) outside
the ion, and electroneutrality, give `∇²φ = κ² φ` with `κ² = ∑ n_i q_i²/(ε k T)`
(Debye & Hückel 1923; McQuarrie, *Statistical Mechanics*, ch. 15).

Proved here, from that radial equation `(1/r²) (r² φ')' = κ² φ` (`r > 0`):
1. `φ(r) = C exp(-κ r)/r` solves it (explicit derivative computation);
2. every solution has the form `c₁ exp(κ r) + c₂ exp(-κ r)` after multiplying by `r`
   (solution of `u'' = κ² u`, `u = r φ`); boundedness of `rφ` forces `c₁ = 0`;
3. Gauss's law at an ion surface `r = a` fixes `C = q exp(κ a)/(4π ε (1 + κ a))`;
plus elementary monotonicity facts about the screened (Yukawa) form, a derived Debye length
formula, and arithmetic on the Manning threshold parameter (the Manning theory itself is not
formalized).
-/

namespace Formal.Physics.DebyeHuckel

/-- The screened (Yukawa) radial profile `C exp(-κ r)/r`. -/
noncomputable def phi (C κ r : ℝ) : ℝ := C * Real.exp (-κ * r) / r

/-- Its radial derivative `-C exp(-κ r) (1 + κ r)/r²`. -/
noncomputable def dphi (C κ r : ℝ) : ℝ := -(C * Real.exp (-κ * r) * (1 + κ * r)) / r ^ 2

/-- The radial flux function `F(r) = r² φ'(r)` of the Yukawa profile, written without division:
`-C exp(-κ r) (1 + κ r)`. -/
noncomputable def flux (C κ r : ℝ) : ℝ := -(C * Real.exp (-κ * r) * (1 + κ * r))

private lemma hasDerivAt_expNeg (κ r : ℝ) :
    HasDerivAt (fun s : ℝ => Real.exp (-κ * s)) (-κ * Real.exp (-κ * r)) r := by
  have := ((hasDerivAt_id' r).const_mul (-κ)).exp
  convert this using 1
  ring

private lemma hasDerivAt_expPos (κ r : ℝ) :
    HasDerivAt (fun s : ℝ => Real.exp (κ * s)) (κ * Real.exp (κ * r)) r := by
  have := ((hasDerivAt_id' r).const_mul κ).exp
  convert this using 1
  ring

/-- **Theorem 1 (the screened Coulomb profile solves the radial linearised PB equation).**
For `r > 0` and any constants `C, κ`:
`φ' = dphi` at `r`; `r² · dphi C κ r = flux C κ r`; the flux function has derivative
`C κ² r exp(-κ r)` at `r`; and hence `(1/r²) (r² φ')' = κ² φ` at `r`. -/
theorem screened_radial_solution (C κ r : ℝ) (hr : 0 < r) :
    HasDerivAt (phi C κ) (dphi C κ r) r ∧
    r ^ 2 * dphi C κ r = flux C κ r ∧
    HasDerivAt (flux C κ) (C * κ ^ 2 * r * Real.exp (-κ * r)) r ∧
    (C * κ ^ 2 * r * Real.exp (-κ * r)) / r ^ 2 = κ ^ 2 * phi C κ r := by
  have hr0 : r ≠ 0 := ne_of_gt hr
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h1 := HasDerivAt.div ((hasDerivAt_expNeg κ r).const_mul C) (hasDerivAt_id' r) hr0
    unfold phi dphi
    convert h1 using 1
    field_simp
    ring
  · unfold dphi flux
    field_simp
  · have h1 := (hasDerivAt_expNeg κ r).mul ((hasDerivAt_id' r).const_mul κ |>.const_add 1)
    have h2 := (h1.const_mul C).neg
    unfold flux
    convert h2 using 1
    · ext s; simp; ring
    · simp; ring
  · unfold phi
    field_simp

/-- **Theorem 2 (general radial solution).** Let `κ > 0` and let `u, u'` be functions on `(0, ∞)` with `HasDerivAt u (u' r) r` and `HasDerivAt u' (κ² u r) r`
for every `r > 0` (that is, `u'' = κ² u`; `u = r φ` for a radial solution `φ`).  Then there are
constants `c₁, c₂` with `u r = c₁ exp(κ r) + c₂ exp(-κ r)` for all `r > 0`. -/
theorem radial_general_solution (κ : ℝ) (hκ : 0 < κ) (u u' : ℝ → ℝ)
    (hu : ∀ r, 0 < r → HasDerivAt u (u' r) r)
    (hu' : ∀ r, 0 < r → HasDerivAt u' (κ ^ 2 * u r) r) :
    ∃ c₁ c₂ : ℝ, ∀ r, 0 < r → u r = c₁ * Real.exp (κ * r) + c₂ * Real.exp (-κ * r) := by
  -- p = (u' + κ u) e^{-κ r} and q = (u' - κ u) e^{κ r} have zero derivative
  have hp : ∀ r, 0 < r → HasDerivAt (fun s => (u' s + κ * u s) * Real.exp (-κ * s)) 0 r := by
    intro r hr
    have h := ((hu' r hr).add ((hu r hr).const_mul κ)).mul (hasDerivAt_expNeg κ r)
    convert h using 1
    simp only [Pi.add_apply]
    ring
  have hq : ∀ r, 0 < r → HasDerivAt (fun s => (u' s - κ * u s) * Real.exp (κ * s)) 0 r := by
    intro r hr
    have h := ((hu' r hr).fun_sub ((hu r hr).const_mul κ)).mul (hasDerivAt_expPos κ r)
    convert h using 1
    ring
  have hconst : ∀ f : ℝ → ℝ, (∀ r, 0 < r → HasDerivAt f 0 r) → ∃ a, ∀ r, 0 < r → f r = a := by
    intro f hf
    obtain ⟨a, ha⟩ := isOpen_Ioi.exists_is_const_of_deriv_eq_zero (isPreconnected_Ioi)
      (f := f) (fun r hr => (hf r hr).differentiableAt.differentiableWithinAt)
      (fun r hr => (hf r hr).deriv)
    exact ⟨a, fun r hr => ha r hr⟩
  obtain ⟨a, ha⟩ := hconst _ hp
  obtain ⟨b, hb⟩ := hconst _ hq
  refine ⟨a / (2 * κ), -b / (2 * κ), fun r hr => ?_⟩
  have h1 := ha r hr
  have h2 := hb r hr
  have hEE : Real.exp (κ * r) * Real.exp (-κ * r) = 1 := by
    rw [← Real.exp_add]; simp
  have e1 : u' r + κ * u r = a * Real.exp (κ * r) := by
    linear_combination (Real.exp (κ * r)) * h1 - (u' r + κ * u r) * hEE
  have e2 : u' r - κ * u r = b * Real.exp (-κ * r) := by
    linear_combination (Real.exp (-κ * r)) * h2 - (u' r - κ * u r) * hEE
  have hκ0 : κ ≠ 0 := ne_of_gt hκ
  have key : u r = (a * Real.exp (κ * r) - b * Real.exp (-κ * r)) / (2 * κ) := by
    rw [eq_div_iff (by positivity)]
    linarith
  rw [key]
  ring

/-- **Theorem 3 (boundedness selects the decaying solution).**
If `c₁ exp(κ r) + c₂ exp(-κ r)` is bounded in absolute value by `M` for all `r > 0`
(`κ > 0`), then `c₁ = 0`.  Consequently the radial solution `φ = u/r` of Theorem 2 that keeps
`r φ` bounded as `r → ∞` is `φ(r) = c₂ exp(-κ r)/r`, i.e. `phi c₂ κ r`. -/
theorem bounded_forces_decay (κ c₁ c₂ M : ℝ) (hκ : 0 < κ)
    (hb : ∀ r, 0 < r → |c₁ * Real.exp (κ * r) + c₂ * Real.exp (-κ * r)| ≤ M) :
    c₁ = 0 := by
  by_contra hne
  have hc : 0 < |c₁| := abs_pos.mpr hne
  set r : ℝ := (M + |c₂|) / (|c₁| * κ) + 1 with hr
  have hMn : 0 ≤ M + |c₂| := by
    have := hb 1 one_pos
    have h0 : 0 ≤ |c₁ * Real.exp (κ * 1) + c₂ * Real.exp (-κ * 1)| := abs_nonneg _
    linarith [abs_nonneg c₂]
  have hrpos : 0 < r := by positivity
  have hbr := hb r hrpos
  have hexp1 : 1 + κ * r ≤ Real.exp (κ * r) := by linarith [Real.add_one_le_exp (κ * r)]
  have hexp2 : Real.exp (-κ * r) ≤ 1 := by
    rw [Real.exp_le_one_iff]; nlinarith
  have hexp2' : 0 < Real.exp (-κ * r) := Real.exp_pos _
  have hexp1' : 0 < Real.exp (κ * r) := Real.exp_pos _
  have habs : |c₁| * Real.exp (κ * r) ≤ M + |c₂| := by
    have h1 : |c₁ * Real.exp (κ * r)| ≤ |c₁ * Real.exp (κ * r) + c₂ * Real.exp (-κ * r)| +
        |c₂ * Real.exp (-κ * r)| := by
      have := abs_sub (c₁ * Real.exp (κ * r) + c₂ * Real.exp (-κ * r)) (c₂ * Real.exp (-κ * r))
      simpa using this
    rw [abs_mul, abs_of_pos hexp1'] at h1
    have h2 : |c₂ * Real.exp (-κ * r)| ≤ |c₂| := by
      rw [abs_mul, abs_of_pos hexp2']
      exact mul_le_of_le_one_right (abs_nonneg _) hexp2
    linarith
  have hlow : M + |c₂| < |c₁| * Real.exp (κ * r) := by
    have h3 : |c₁| * (1 + κ * r) ≤ |c₁| * Real.exp (κ * r) :=
      mul_le_mul_of_nonneg_left hexp1 hc.le
    have h4 : M + |c₂| < |c₁| * (1 + κ * r) := by
      have : (M + |c₂|) = (|c₁| * κ) * ((M + |c₂|) / (|c₁| * κ)) := by
        field_simp
      have hk : 0 < |c₁| * κ := mul_pos hc hκ
      have : κ * r * |c₁| = (M + |c₂|) + |c₁| * κ := by
        rw [hr]; field_simp
      nlinarith [abs_nonneg c₁]
    linarith
  linarith

/-- **Theorem 4 (every radially symmetric solution of the linearised PB equation).**
Let `κ > 0` and let `φ` be a function on `(0, ∞)` with radial derivative `φ'` such that the radial
flux `F(r) = r² φ'(r)` is differentiable with `F' = κ² r² φ`, i.e. `(1/r²)(r² φ')' = κ² φ`.
Then `r φ(r) = c₁ exp(κ r) + c₂ exp(-κ r)` for some constants; and if `r φ(r)` is bounded
(|r φ| ≤ M), then `φ(r) = c₂ exp(-κ r)/r = phi c₂ κ r` for all `r > 0`. -/
theorem radial_pb_solution (κ : ℝ) (hκ : 0 < κ) (φ φ' F : ℝ → ℝ)
    (hφ : ∀ r, 0 < r → HasDerivAt φ (φ' r) r)
    (hF : ∀ r, 0 < r → F r = r ^ 2 * φ' r)
    (hF' : ∀ r, 0 < r → HasDerivAt F (κ ^ 2 * r ^ 2 * φ r) r) :
    (∃ c₁ c₂ : ℝ, ∀ r, 0 < r → r * φ r = c₁ * Real.exp (κ * r) + c₂ * Real.exp (-κ * r)) ∧
    ∀ M : ℝ, (∀ r, 0 < r → |r * φ r| ≤ M) →
      ∃ c₂ : ℝ, ∀ r, 0 < r → φ r = phi c₂ κ r := by
  have hu : ∀ r, 0 < r → HasDerivAt (fun s => s * φ s) (φ r + F r / r) r := by
    intro r hr
    have h := (hasDerivAt_id' r).mul (hφ r hr)
    convert h using 1
    rw [hF r hr]
    field_simp
  have hu' : ∀ r, 0 < r → HasDerivAt (fun s => φ s + F s / s) (κ ^ 2 * (r * φ r)) r := by
    intro r hr
    have h := (hφ r hr).add (HasDerivAt.div (hF' r hr) (hasDerivAt_id' r) hr.ne')
    convert h using 1
    rw [hF r hr]
    field_simp
    ring
  obtain ⟨c₁, c₂, hc⟩ := radial_general_solution κ hκ (fun s => s * φ s)
    (fun s => φ s + F s / s) hu hu'
  refine ⟨⟨c₁, c₂, hc⟩, fun M hM => ?_⟩
  have hc1 : c₁ = 0 := by
    apply bounded_forces_decay κ c₁ c₂ M hκ
    intro r hr
    rw [← hc r hr]
    exact hM r hr
  refine ⟨c₂, fun r hr => ?_⟩
  have := hc r hr
  rw [hc1, zero_mul, zero_add] at this
  unfold phi
  rw [eq_div_iff hr.ne']
  linarith

/-- **Theorem 5 (Gauss's law at the ion surface fixes the constant).**
For `a > 0`, `ε > 0`, `κ ≥ 0` and charge `q`, put `C = q exp(κ a)/(4π ε (1 + κ a))`.  Then the
electric flux through the sphere `r = a`, `-4π ε a² φ'(a)`, equals `q`; conversely any `C'`
with this flux property equals `C`.  Moreover
`φ(r) = q/(4π ε (1 + κ a)) · exp(-κ (r - a))/r`. -/
theorem dh_constant (q κ a ε : ℝ) (ha : 0 < a) (hε : 0 < ε) (hκ : 0 ≤ κ) :
    let C := q * Real.exp (κ * a) / (4 * Real.pi * ε * (1 + κ * a))
    (-(4 * Real.pi * ε * a ^ 2) * dphi C κ a = q) ∧
    (∀ C' : ℝ, -(4 * Real.pi * ε * a ^ 2) * dphi C' κ a = q → C' = C) ∧
    (∀ r, phi C κ r = q / (4 * Real.pi * ε * (1 + κ * a)) * (Real.exp (-κ * (r - a)) / r)) := by
  intro C
  have hπ : 0 < Real.pi := Real.pi_pos
  have h1 : 0 < 1 + κ * a := by positivity
  have hden : 4 * Real.pi * ε * (1 + κ * a) ≠ 0 := by positivity
  have hexp : Real.exp (κ * a) * Real.exp (-κ * a) = 1 := by rw [← Real.exp_add]; simp
  have hmain : ∀ C' : ℝ, -(4 * Real.pi * ε * a ^ 2) * dphi C' κ a =
      4 * Real.pi * ε * C' * Real.exp (-κ * a) * (1 + κ * a) := by
    intro C'
    unfold dphi
    field_simp
  refine ⟨?_, ?_, ?_⟩
  · rw [hmain]
    dsimp only [C]
    calc 4 * Real.pi * ε * (q * Real.exp (κ * a) / (4 * Real.pi * ε * (1 + κ * a))) *
          Real.exp (-κ * a) * (1 + κ * a) = q * (Real.exp (κ * a) * Real.exp (-κ * a)) := by
          field_simp
      _ = q := by rw [hexp, mul_one]
  · intro C' h
    rw [hmain] at h
    have hE : Real.exp (κ * a) = (Real.exp (-κ * a))⁻¹ := by
      rw [← Real.exp_neg]; congr 1; ring
    have hpos : 4 * Real.pi * ε * Real.exp (-κ * a) * (1 + κ * a) ≠ 0 := by positivity
    have hC' : C' = q / (4 * Real.pi * ε * Real.exp (-κ * a) * (1 + κ * a)) := by
      rw [eq_div_iff hpos]; linarith
    rw [hC']
    dsimp only [C]
    rw [hE]
    field_simp
  · intro r
    unfold phi
    dsimp only [C]
    have : Real.exp (-κ * (r - a)) = Real.exp (-κ * r) * Real.exp (κ * a) := by
      rw [← Real.exp_add]; ring_nf
    rw [this]
    field_simp

/-- Theorem 6 (elementary monotonicity of the Yukawa factor; the profile itself is derived in
Theorems 1-5):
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

/-- Theorem 7 (scaling of a Debye length of the form `C / √I`).  Here `λ_D = 1/κ` with
`κ² = c I` (`c = 2 N_A e²/(ε k_B T)` for a 1:1 electrolyte with `I` in mol per volume; the
formula for `κ²` is cited, not derived), so `C = 1/√c`; see `debye_length_from_kappa`.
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

/-- Theorem 8 (pointwise bound on the screened pair potential beyond a cutoff).
For `κ > 0` and `0 < r_c ≤ r` the pair potential satisfies `|q| exp(-κ r) / r ≤ |q| exp(-κ r_c) / r_c`. -/
theorem cutoff_trunc_bound (k rc r q : ℝ)
    (hk : 0 < k) (hrc : 0 < rc) (hr : rc ≤ r) :
    |q| * (Real.exp (-k * r) / r) ≤ |q| * (Real.exp (-k * rc) / rc) := by
  have hr_pos : 0 < r := lt_of_lt_of_le hrc hr
  have h1 : Real.exp (-k * r) ≤ Real.exp (-k * rc) := Real.exp_le_exp.mpr (by nlinarith)
  have h2 : Real.exp (-k * r) / r ≤ Real.exp (-k * rc) / rc :=
    le_trans (div_le_div_of_nonneg_right h1 (le_of_lt hr_pos))
             (div_le_div_of_nonneg_left (le_of_lt (Real.exp_pos _)) hrc hr)
  exact mul_le_mul_of_nonneg_left h2 (abs_nonneg q)

/-- Theorem 9 (monotonicity of a screened attractive pair energy in `κ`):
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

/-- Theorem 10 (arithmetic on the Manning parameter; NOT a derivation of Manning condensation).
For `ξ = ℓ_B / b` (`ℓ_B, b > 0`): `1 < ξ ↔ b < ℓ_B`, and for `ξ > 1` the numbers `1 - 1/ξ` and
`1/ξ` lie in `(0, 1)`.  That condensation sets in at `ξ = 1` with condensed fraction `1 - 1/ξ`
is Manning's limiting law (Manning 1969), taken from the literature and not formalized. -/
theorem manning_threshold_arith (lB b : ℝ) (_hlB : 0 < lB) (hb : 0 < b) :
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


/-- Theorem 7 (Debye length from the screening parameter, with `debye_len_inv_sqrt`): for `c, I > 0` and `κ = √(c I)`,
`1/κ = (1/√c)/√I`. -/
theorem debye_length_from_kappa (c I : ℝ) (hc : 0 < c) (hI : 0 < I) :
    1 / Real.sqrt (c * I) = (1 / Real.sqrt c) / Real.sqrt I := by
  rw [Real.sqrt_mul hc.le]
  field_simp

end Formal.Physics.DebyeHuckel
