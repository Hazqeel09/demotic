import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Conical funnel wall: friction, capture region, and elementary supporting lemmas

Part II is the main content (a 2D contact model stated in its docstring):
* `reaches_throat_iff`: reachability of a point at distance `L` along a wall under constant
  acceleration `a` and entry speed `v₀`, both directions.
* `funnel_capture_region`: the capture region `(r, v₀)` of a conical wall with Coulomb friction.
* `funnel_capture_radius`: its closed form `r - r_t ≤ v₀² / (2 g (μ - cot β))` in the jamming
  regime.

Part I (elementary supporting lemmas, original names kept):
1. `friction_jamming_wall`: `g (cos β - μ sin β) > 0 ↔ tan β < 1/μ`.
2. `ballistic_rim_capture`: root and monotonicity of the free-fall time.
3. `inelastic_bounce_ceil`: algebraic reformulation of `e² E₀ < H_f` (not a collision model).
4. `magnetic_pull_in_rad`: inequality rearrangement for an assumed force law.
5. `funnel_depth_tradeoff`: `μ R < R / tan β` from `tan β < 1/μ`.
-/

namespace Formal.Geometry.FunnelDocking

/-- **Theorem 1 (Sign of `g (cos β - μ sin β)` versus `tan β` and `1/μ`).**
For `g, μ > 0` and `β ∈ (0, π / 2)`:
(a) `0 < g * (cos β - μ * sin β) ↔ tan β < 1 / μ`;
(b) `g * (cos β - μ * sin β) ≤ 0 ↔ 1 / μ ≤ tan β`.
Physical reading (incline with Coulomb friction) is in PROOF.md. -/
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

/-- **Theorem 2 (Nonnegative root of `g t²/2 + v_z t = h_d` and its monotonicity).**
For `g > 0`, `0 ≤ h_d ≤ h'_d`, `v_z, v_r ≥ 0`, `t = (-v_z + √(v_z² + 2 g h_d)) / g` satisfies
(a) `0 ≤ t`; (b) `g t² / 2 + v_z t = h_d`; (c) `t ≤ t'` for the same expression at `h'_d`, hence
`e_r + v_r t ≤ e_r + v_r t'`. No capture condition is stated. -/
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

/-- **Theorem 3 (Algebra of the quantity `e² (h_d + v₀² / (2 g))`).**
For `0 ≤ e < 1`, `g > 0`, with `E₀ = h_d + v₀² / (2 g)`:
(a) `e² E₀ < H_f ↔ e² (2 g h_d + v₀²) < 2 g H_f`;
(b) `0 < E₀ → e² E₀ < E₀`.
This is a rearrangement of inequalities; no collision or rebound model is proved. -/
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

/-- **Theorem 4 (Rearrangement of `F < C / (r² + d₀²)`).**
For `d₀, F > 0`: `F < C / (r² + d₀²) ↔ r² < C / F - d₀²`.
(`C` is `C_m`; the force law is an assumption of the motivating model, not derived.) -/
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

/-- **Theorem 5 (`tan β < 1/μ` gives `μ R < R / tan β`).**
For `R, μ > 0`, `β ∈ (0, π / 2)` with `tan β < 1 / μ`: `μ * R < R / tan β`. -/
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


/-! ## Part II: capture region of a conical funnel wall (2D contact model)

Contact model (stated assumptions, not derived): a point mass moves in a vertical plane along a
straight funnel wall that makes half-angle `β` with the vertical; gravity `g`; Coulomb friction
coefficient `μ` with static and kinetic coefficients equal; the mass stays in contact with the wall
and has tangential (down-slope) speed `v₀ ≥ 0` at the point where it meets the wall, which is at
down-slope distance `L` from the throat.  While sliding, the down-slope acceleration is
`a = g (cos β - μ sin β)`.  If the speed reaches zero and `a ≤ 0` the mass stays at rest (static
friction suffices exactly when `a ≤ 0`).  No impact, rotation or normal bounce is modelled. -/

/-- Down-slope acceleration of a sliding point mass on the funnel wall. -/
noncomputable def slideAcc (g β μ : ℝ) : ℝ := g * (Real.cos β - μ * Real.sin β)

/-- The mass, starting at speed `v₀` and sliding with acceleration `a`, arrives at down-slope
distance `L`: at some time `t ≥ 0` the position `v₀ t + a t² / 2` equals `L` and the speed
`v₀ + a t` is still nonnegative (so it has not stopped before; the speed is affine in time, so it
is nonnegative on all of `[0, t]`). -/
def ReachesThroat (v₀ a L : ℝ) : Prop :=
  ∃ t : ℝ, 0 ≤ t ∧ 0 ≤ v₀ + a * t ∧ v₀ * t + a * t ^ 2 / 2 = L

/-- **Theorem 6 (Reachability along a wall under constant acceleration; both directions).**
For `v₀ ≥ 0`, `L > 0`: `ReachesThroat v₀ a L ↔ (0 < v₀ ∨ 0 < a) ∧ 0 ≤ v₀² + 2 a L`.
In particular with `v₀ = 0` the mass reaches `L` iff `a > 0`, and with `a < 0` (and `v₀ > 0`) iff
`2 (-a) L ≤ v₀²`; the boundary `2 (-a) L = v₀²` is included (the speed at arrival is not part of
the statement). -/
theorem reaches_throat_iff {v₀ a L : ℝ} (hv : 0 ≤ v₀) (hL : 0 < L) :
    ReachesThroat v₀ a L ↔ (0 < v₀ ∨ 0 < a) ∧ 0 ≤ v₀ ^ 2 + 2 * a * L := by
  constructor
  · rintro ⟨t, ht, hvt, hpos⟩
    have hD : v₀ ^ 2 + 2 * a * L = (v₀ + a * t) ^ 2 := by rw [← hpos]; ring
    refine ⟨?_, by rw [hD]; positivity⟩
    by_contra hcon
    push Not at hcon
    have hv0 : v₀ = 0 := le_antisymm hcon.1 hv
    rw [hv0] at hpos
    nlinarith [sq_nonneg t, hcon.2]
  · rintro ⟨hva, hD⟩
    by_cases ha : a = 0
    · subst ha
      have hv0 : 0 < v₀ := by
        rcases hva with h | h
        · exact h
        · exact absurd h (lt_irrefl _)
      refine ⟨L / v₀, by positivity, by simpa using hv, ?_⟩
      field_simp; ring
    · have hsq := Real.sq_sqrt hD
      have hs0 := Real.sqrt_nonneg (v₀ ^ 2 + 2 * a * L)
      have hsv : (Real.sqrt (v₀ ^ 2 + 2 * a * L)) ^ 2 - v₀ ^ 2 = 2 * a * L := by linarith
      refine ⟨(Real.sqrt (v₀ ^ 2 + 2 * a * L) - v₀) / a, ?_, ?_, ?_⟩
      · rcases lt_or_gt_of_ne ha with hneg | hpos
        · apply div_nonneg_of_nonpos _ hneg.le
          have : Real.sqrt (v₀ ^ 2 + 2 * a * L) ≤ v₀ :=
            Real.sqrt_le_iff.mpr ⟨hv, by nlinarith⟩
          linarith
        · apply div_nonneg _ hpos.le
          have : v₀ ≤ Real.sqrt (v₀ ^ 2 + 2 * a * L) :=
            Real.le_sqrt_of_sq_le (by nlinarith)
          linarith
      · rw [mul_div_cancel₀ _ ha]; linarith
      · field_simp
        nlinarith [hsv]

/-- **Theorem 7 (Capture region of a conical funnel wall).**
For `g > 0`, `β ∈ (0, π/2)`, `μ > 0`, throat radius `0 < r_t < r` and entry speed `v₀ ≥ 0` at the
wall point of radial coordinate `r` (down-slope distance `L = (r - r_t) / sin β` from the throat):
the mass reaches the throat iff
`(0 < v₀ ∨ tan β < 1/μ) ∧ 0 ≤ v₀² + 2 g (cot β - μ) (r - r_t)`.
Consequently: if `tan β < 1/μ`, every entry point and speed is captured; if `tan β ≥ 1/μ`,
nothing is captured from rest (`v₀ = 0`); the radius formula for `tan β > 1/μ` is
`funnel_capture_radius`. -/
theorem funnel_capture_region {g β μ r rt v₀ : ℝ} (hg : 0 < g) (hβ0 : 0 < β)
    (hβpi : β < Real.pi / 2) (hμ : 0 < μ) (hrt : rt < r) (hv : 0 ≤ v₀) :
    ReachesThroat v₀ (slideAcc g β μ) ((r - rt) / Real.sin β) ↔
      (0 < v₀ ∨ Real.tan β < 1 / μ) ∧
        0 ≤ v₀ ^ 2 + 2 * g * (Real.cos β / Real.sin β - μ) * (r - rt) := by
  have hsin : 0 < Real.sin β := Real.sin_pos_of_pos_of_lt_pi hβ0 (by linarith [Real.pi_pos])
  have hL : 0 < (r - rt) / Real.sin β := div_pos (by linarith) hsin
  have hfr := (friction_jamming_wall (g := g) hg hβ0 hβpi hμ).1
  rw [reaches_throat_iff hv hL]
  have hid : 2 * slideAcc g β μ * ((r - rt) / Real.sin β)
      = 2 * g * (Real.cos β / Real.sin β - μ) * (r - rt) := by
    unfold slideAcc; field_simp
  rw [hid]
  have hacc : 0 < slideAcc g β μ ↔ Real.tan β < 1 / μ := hfr
  rw [hacc]

/-- **Theorem 8 (Capture radius in the jamming regime).**
If `cot β < μ` (equivalently `tan β > 1/μ`) and `v₀ > 0`, then the mass entering the wall at radial
coordinate `r > r_t` with speed `v₀` reaches the throat iff
`r - r_t ≤ v₀² / (2 g (μ - cot β))`; equality is included in the iff (arrival speed is not part of the statement). -/
theorem funnel_capture_radius {g β μ r rt v₀ : ℝ} (hg : 0 < g) (hβ0 : 0 < β)
    (hβpi : β < Real.pi / 2) (hrt : rt < r) (hv : 0 < v₀)
    (hjam : Real.cos β / Real.sin β < μ) :
    ReachesThroat v₀ (slideAcc g β μ) ((r - rt) / Real.sin β) ↔
      r - rt ≤ v₀ ^ 2 / (2 * g * (μ - Real.cos β / Real.sin β)) := by
  have hsin : 0 < Real.sin β := Real.sin_pos_of_pos_of_lt_pi hβ0 (by linarith [Real.pi_pos])
  have hL : 0 < (r - rt) / Real.sin β := div_pos (by linarith) hsin
  rw [reaches_throat_iff hv.le hL]
  have hid : 2 * slideAcc g β μ * ((r - rt) / Real.sin β)
      = 2 * g * (Real.cos β / Real.sin β - μ) * (r - rt) := by
    unfold slideAcc; field_simp
  rw [hid]
  have hden : 0 < 2 * g * (μ - Real.cos β / Real.sin β) := by
    have : 0 < μ - Real.cos β / Real.sin β := by linarith
    positivity
  rw [le_div_iff₀ hden]
  constructor
  · rintro ⟨_, h⟩; nlinarith
  · intro h; exact ⟨Or.inl hv, by nlinarith⟩

end Formal.Geometry.FunnelDocking
