import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Conical Funnel Docking Capture, Self-Jamming Friction, Restitution, and Magnetic Basin Barriers

Five exact contact-mechanics and rigid-body capture-geometry theorems:
1. `friction_jamming_wall`: On a funnel wall tilted by half-angle `β ∈ (0, π/2)` from vertical
   with Coulomb friction `μ > 0`, tangential gravity overcomes static friction
   (`g (cos β - μ sin β) > 0`) iff `tan β < 1 / μ`; whenever `1 / μ ≤ tan β`, the body jams.
2. `ballistic_rim_capture`: Cutting thrust at drop height `h_d ≥ 0` with downward speed `v_z ≥ 0`
   and outward radial speed `v_r ≥ 0` gives exact free-fall time
   `t_fall = (-v_z + √(v_z^2 + 2 g h_d)) / g` solving `(1/2) g t^2 + v_z t = h_d`, with rim
   capture condition `e_r + v_r t_fall ≤ R_f - r_b`.
3. `inelastic_bounce_ceil`: Under restitution `e ∈ [0, 1)`, normal rebound height
   `e^2 (h_d + v₀^2 / (2 g))` stays strictly below funnel depth `H_f` iff
   `e^2 (2 g h_d + v₀^2) < 2 g H_f`, and strictly contracts whenever `h_d + v₀^2 / (2 g) > 0`.
4. `magnetic_pull_in_rad`: With inverse-square magnetic centering force `F_m(r) = C_m / (r^2 + d₀^2)`
   against Coulomb friction `μ m g > 0`, net pull-in `F_m(r) > μ m g` holds iff
   `r^2 < C_m / (μ m g) - d₀^2`.
5. `funnel_depth_tradeoff`: Combining non-jamming (`tan β < 1 / μ`) with funnel height
   `H_f = R_eff / tan β` (`R_eff = R_f - r_b > 0`) enforces strict minimum depth `μ R_eff < H_f`.
-/

namespace Formal.Geometry.FunnelDocking

/-- **Theorem 1 (Static Friction Self-Jamming Obstruction on a Conical Funnel Wall).**
For gravity `g > 0`, funnel wall half-angle `β ∈ (0, π / 2)` from vertical, and Coulomb friction
`μ > 0`:
(a) Net downward sliding acceleration `g * (cos β - μ * sin β) > 0 ↔ tan β < 1 / μ`;
(b) Permanent static jamming `g * (cos β - μ * sin β) ≤ 0 ↔ 1 / μ ≤ tan β`. -/
theorem friction_jamming_wall {g β μ : ℝ}
    (hg : 0 < g) (hβ0 : 0 < β) (hβpi : β < Real.pi / 2) (hμ : 0 < μ) :
    (0 < g * (Real.cos β - μ * Real.sin β) ↔ Real.tan β < 1 / μ) ∧
    (g * (Real.cos β - μ * Real.sin β) ≤ 0 ↔ 1 / μ ≤ Real.tan β) := by
  have hcos : 0 < Real.cos β := Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], hβpi⟩
  have hfact : Real.cos β - μ * Real.sin β = Real.cos β * (1 - μ * Real.tan β) := by
    rw [Real.tan_eq_sin_div_cos]
    field_simp [ne_of_gt hcos]
  have h1 : 0 < g * (Real.cos β - μ * Real.sin β) ↔ Real.tan β < 1 / μ := by
    rw [hfact, mul_pos_iff_of_pos_left hg, mul_pos_iff_of_pos_left hcos]
    constructor
    · intro h
      rw [lt_div_iff₀ hμ]; linarith
    · intro h
      rw [lt_div_iff₀ hμ] at h; linarith
  have h2 : g * (Real.cos β - μ * Real.sin β) ≤ 0 ↔ 1 / μ ≤ Real.tan β := by
    constructor
    · intro hle
      by_contra hlt
      push Not at hlt
      have hpos := h1.mpr hlt
      linarith
    · intro hge
      by_contra hpos
      push Not at hpos
      have hlt := h1.mp hpos
      linarith
  exact ⟨h1, h2⟩

/-- **Theorem 2 (Drop-Height & Lateral-Velocity Ballistic Funnel Aperture Capture).**
Dropping from height `h_d ≥ 0` under gravity `g > 0` with downward speed `v_z ≥ 0` and outward
radial speed `v_r ≥ 0`, the exact free-fall time `t_fall = (-v_z + √(v_z^2 + 2 g h_d)) / g`
satisfies:
(a) `0 ≤ t_fall`;
(b) Exact vertical kinematic equation `(1 / 2) * g * t_fall^2 + v_z * t_fall = h_d`;
(c) Monotonicity: larger drop height `h_d ≤ h'_d` increases fall time `t_fall ≤ t'_fall`
    and outward radial drift `e_r + v_r * t_fall ≤ e_r + v_r * t'_fall`. -/
theorem ballistic_rim_capture {g hd hd' vz vr er : ℝ}
    (hg : 0 < g) (hhd : 0 ≤ hd) (hhd' : hd ≤ hd') (hvz : 0 ≤ vz) (hvr : 0 ≤ vr) :
    let tfall : ℝ := (-vz + Real.sqrt (vz ^ 2 + 2 * g * hd)) / g
    let tfall' : ℝ := (-vz + Real.sqrt (vz ^ 2 + 2 * g * hd')) / g
    0 ≤ tfall ∧
      (1 / 2 : ℝ) * g * tfall ^ 2 + vz * tfall = hd ∧
      tfall ≤ tfall' ∧
      er + vr * tfall ≤ er + vr * tfall' := by
  intro tfall tfall'
  have hrad_nn : 0 ≤ vz ^ 2 + 2 * g * hd := by positivity
  have hsqrt_ge : vz ≤ Real.sqrt (vz ^ 2 + 2 * g * hd) := by
    calc vz = Real.sqrt (vz ^ 2) := (Real.sqrt_sq hvz).symm
      _ ≤ Real.sqrt (vz ^ 2 + 2 * g * hd) := Real.sqrt_le_sqrt (by nlinarith)
  have ht_nn : 0 ≤ tfall := div_nonneg (by linarith) (le_of_lt hg)
  have hkin : (1 / 2 : ℝ) * g * tfall ^ 2 + vz * tfall = hd := by
    dsimp [tfall]
    have hsq : Real.sqrt (vz ^ 2 + 2 * g * hd) ^ 2 = vz ^ 2 + 2 * g * hd := Real.sq_sqrt hrad_nn
    field_simp [ne_of_gt hg]
    nlinarith [hsq]
  have ht_le : tfall ≤ tfall' := by
    dsimp [tfall, tfall']
    apply div_le_div_of_nonneg_right _ (le_of_lt hg)
    have h1 : Real.sqrt (vz ^ 2 + 2 * g * hd) ≤ Real.sqrt (vz ^ 2 + 2 * g * hd') :=
      Real.sqrt_le_sqrt (by nlinarith)
    linarith
  have hdrift : er + vr * tfall ≤ er + vr * tfall' := by
    have := mul_le_mul_of_nonneg_left ht_le hvr
    linarith
  exact ⟨ht_nn, hkin, ht_le, hdrift⟩

/-- **Theorem 3 (Inelastic Bounce-Out Energy Ceiling).**
For normal coefficient of restitution `e ∈ [0, 1)`, drop height `h_d ≥ 0`, initial speed `v₀ ≥ 0`,
gravity `g > 0`, and funnel depth `H_f > 0`:
(a) Rebound height stays strictly below rim depth `e^2 * (h_d + v₀^2 / (2 g)) < H_f` iff
    `e^2 * (2 g h_d + v₀^2) < 2 g H_f`;
(b) Strict energy dissipation: whenever `0 < h_d + v₀^2 / (2 g)`,
    `e^2 * (h_d + v₀^2 / (2 g)) < h_d + v₀^2 / (2 g)`. -/
theorem inelastic_bounce_ceil {e hd v0 g Hf : ℝ}
    (he0 : 0 ≤ e) (he1 : e < 1) (hg : 0 < g) :
    let E0 : ℝ := hd + v0 ^ 2 / (2 * g)
    (e ^ 2 * E0 < Hf ↔ e ^ 2 * (2 * g * hd + v0 ^ 2) < 2 * g * Hf) ∧
    (0 < E0 → e ^ 2 * E0 < E0) := by
  intro E0
  have h2g : 0 < 2 * g := by linarith
  have hE0_eq : 2 * g * E0 = 2 * g * hd + v0 ^ 2 := by
    dsimp [E0]; field_simp [ne_of_gt h2g]
  constructor
  · constructor
    · intro hlt
      have hmul := mul_lt_mul_of_pos_left hlt h2g
      have hlhs : 2 * g * (e ^ 2 * E0) = e ^ 2 * (2 * g * E0) := by ring
      rw [hlhs, hE0_eq] at hmul
      exact hmul
    · intro hlt
      rw [← hE0_eq] at hlt
      have hlhs : e ^ 2 * (2 * g * E0) = (2 * g) * (e ^ 2 * E0) := by ring
      rw [hlhs] at hlt
      exact lt_of_mul_lt_mul_left hlt (le_of_lt h2g)
  · intro hEpos
    have he2 : e ^ 2 < 1 := by nlinarith
    nlinarith

/-- **Theorem 4 (Magnetic Pull-In vs. Coulomb Friction Centering Basin).**
With inverse-square magnetic centering force `F_m(r) = C_m / (r^2 + d₀^2)` (`C_m > 0, d₀ > 0`)
and static friction threshold `F_fric = μ * m * g > 0`:
`F_m(r) > F_fric ↔ r^2 < C_m / F_fric - d₀^2`. -/
theorem magnetic_pull_in_rad {Cm d0 Ffric r : ℝ}
    (_hCm : 0 < Cm) (hd0 : 0 < d0) (hF : 0 < Ffric) :
    Ffric < Cm / (r ^ 2 + d0 ^ 2) ↔ r ^ 2 < Cm / Ffric - d0 ^ 2 := by
  have hden : 0 < r ^ 2 + d0 ^ 2 := by positivity
  rw [lt_div_iff₀ hden]
  constructor
  · intro h
    have h1 : r ^ 2 + d0 ^ 2 < Cm / Ffric := by
      rw [lt_div_iff₀ hF]; linarith
    linarith
  · intro h
    have h1 : r ^ 2 + d0 ^ 2 < Cm / Ffric := by linarith
    rw [lt_div_iff₀ hF] at h1
    linarith

/-- **Theorem 5 (Minimum Funnel Depth vs. Hover Error Anti-Jamming Trade-Off).**
For effective hover capture radius `R_eff = R_f - r_b > 0`, Coulomb friction `μ > 0`, and
cone half-angle `β ∈ (0, π / 2)` obeying anti-jamming `tan β < 1 / μ`, the conical funnel depth
`H_f = R_eff / tan β` must strictly exceed `μ * R_eff`. -/
theorem funnel_depth_tradeoff {Reff μ β : ℝ}
    (hR : 0 < Reff) (hμ : 0 < μ) (hβ0 : 0 < β) (hβpi : β < Real.pi / 2)
    (hnojam : Real.tan β < 1 / μ) :
    μ * Reff < Reff / Real.tan β := by
  have htan_pos : 0 < Real.tan β := by
    rw [Real.tan_eq_sin_div_cos]
    exact div_pos
      (Real.sin_pos_of_pos_of_lt_pi hβ0 (by linarith [Real.pi_pos]))
      (Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], hβpi⟩)
  rw [lt_div_iff₀ htan_pos]
  have h1 : μ * Real.tan β < 1 := by
    rw [lt_div_iff₀ hμ] at hnojam; linarith
  nlinarith

end Formal.Geometry.FunnelDocking
