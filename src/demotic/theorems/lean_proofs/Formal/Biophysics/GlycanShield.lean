import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Normed.Module.Ball.Pointwise
import Mathlib.Analysis.Normed.Affine.Convex
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Hard-Sphere Accessibility Geometry: Probe Locus, Cap Solid Angle, Cap Union Bound, Cleft Clearance

Geometric model (stated explicitly): atoms are open balls in a real normed space; a solvent probe
is an open ball of radius `r_p > 0`; the probe is *admissible* at center `c` when its ball is
disjoint from every atom ball (hard-sphere steric exclusion). Nothing here is a statement about
any particular molecule or about biological or pharmacological effect.

1. `probe_center_locus`: probe at `c` is disjoint from the atom ball `B(a, R)` iff
   `R + r_p ≤ dist c a` (the Lee–Richards "probe-center" surface is the sphere of radius `R + r_p`).
   `probe_radius_area`: the area ratio of the spheres of radii `R + r_p` and `R` (area `4πρ²` is
   the model for a single isolated atom; overlaps between atoms are not treated).
2. `glycan_cone_solid`: the solid angle of a cone of half-angle `α` is taken to be
   `∫₀^α 2π sin θ dθ` (polar-coordinate area element; modelling assumption), which equals
   `2π (1 - cos α)`; it lies in `(0, 4π)` for `α ∈ (0, π)` and is strictly increasing.
3. `cap_union_bound`, `cap_union_exact_of_disjoint`, `glycan_shield_floor`: for a probability
   measure `μ` and measurable sets (shields) `S_i`, `μ(⋂ Sᵢᶜ) ≥ 1 - ∑ μ(Sᵢ)`, with equality for
   pairwise disjoint shields; with the cap fractions `(1 - cos αᵢ)/2` as a hypothesis (they are the
   values for the uniform measure on the sphere).
4. `steric_probe_wall`: a probe ball touching the segment between two atom centers and disjoint
   from both atoms exists iff `R₁ + R₂ + 2 r_p ≤ dist a₁ a₂`.
5. `solv_bsa_monotone`: arithmetic of the *assumed* linear model `ΔG = -γ BSA` (trivial).
-/

namespace Formal.Biophysics.GlycanShield

open scoped BigOperators
open MeasureTheory Metric

/-- **Probe-center locus.** In a nontrivial real normed space, the open probe ball `B(c, r)` is
disjoint from the open atom ball `B(a, R)` iff `R + r ≤ dist a c`, for `R, r > 0`. -/
theorem probe_center_locus {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E]
    {a c : E} {R r : ℝ} (hR : 0 < R) (hr : 0 < r) :
    Disjoint (ball a R) (ball c r) ↔ R + r ≤ dist a c :=
  disjoint_ball_ball_iff hR hr

/-- **Sphere area ratio.** For `R, r_p > 0`: `4π (R + r_p)² / (4π R²) = (1 + r_p/R)² > 1`
(areas of the probe-center sphere and of the atom sphere, for one isolated atom). -/
theorem probe_radius_area {R rp : ℝ} (hR : 0 < R) (hrp : 0 < rp) :
    (4 * Real.pi * (R + rp) ^ 2) / (4 * Real.pi * R ^ 2) = (1 + rp / R) ^ 2 ∧
      1 < (1 + rp / R) ^ 2 := by
  have hpi : Real.pi ≠ 0 := ne_of_gt Real.pi_pos
  have hRne : R ≠ 0 := ne_of_gt hR
  have hid : (4 * Real.pi * (R + rp) ^ 2) / (4 * Real.pi * R ^ 2) = (1 + rp / R) ^ 2 := by
    field_simp [hpi, hRne]
  refine ⟨hid, ?_⟩
  have hpos : 0 < rp / R := div_pos hrp hR
  nlinarith

/-- Solid angle of a cone of half-angle `t`, taken as `∫₀^t 2π sin θ dθ` (modelling assumption:
the polar-coordinate area element on the unit sphere). -/
noncomputable def capSolidAngle (t : ℝ) : ℝ := ∫ θ in (0 : ℝ)..t, 2 * Real.pi * Real.sin θ

theorem capSolidAngle_eq (t : ℝ) : capSolidAngle t = 2 * Real.pi * (1 - Real.cos t) := by
  unfold capSolidAngle
  rw [intervalIntegral.integral_const_mul, integral_sin, Real.cos_zero]

/-- **Cone solid angle.** For `α ∈ (0, π)`: `0 < Ω(α) < 4π` and `Ω(α) = 2π(1 - cos α)`;
`(1 - cos(π/2))/2 = 1/2`; and `Ω` is strictly increasing on `[0, π]`. -/
theorem glycan_cone_solid {α α₁ α₂ : ℝ}
    (hα0 : 0 < α) (hαpi : α < Real.pi)
    (h10 : 0 ≤ α₁) (h12 : α₁ < α₂) (h2pi : α₂ ≤ Real.pi) :
    capSolidAngle α = 2 * Real.pi * (1 - Real.cos α) ∧
    0 < capSolidAngle α ∧ capSolidAngle α < 4 * Real.pi ∧
      (1 - Real.cos (Real.pi / 2)) / 2 = 1 / 2 ∧
      capSolidAngle α₁ < capSolidAngle α₂ := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hcos_lt1 : Real.cos α < 1 := by
    have h := Real.strictAntiOn_cos ⟨le_refl 0, le_of_lt hpi⟩ ⟨le_of_lt hα0, le_of_lt hαpi⟩ hα0
    simpa [Real.cos_zero] using h
  have hcos_gt : -1 < Real.cos α := by
    have h := Real.strictAntiOn_cos ⟨le_of_lt hα0, le_of_lt hαpi⟩ ⟨le_of_lt hpi, le_refl Real.pi⟩ hαpi
    simpa [Real.cos_pi] using h
  have hmono : Real.cos α₂ < Real.cos α₁ :=
    Real.strictAntiOn_cos ⟨h10, le_trans (le_of_lt h12) h2pi⟩ ⟨le_trans h10 (le_of_lt h12), h2pi⟩ h12
  rw [capSolidAngle_eq, capSolidAngle_eq, capSolidAngle_eq]
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · nlinarith
  · nlinarith
  · rw [Real.cos_pi_div_two]; norm_num
  · nlinarith

section Shields

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **Union bound for shields.** For a probability measure `μ` and measurable shields
`S : Fin K → Set Ω`, the unshielded set `(⋃ i, S i)ᶜ` has measure at least `1 - ∑ μ(S i)`. -/
theorem cap_union_bound (μ : Measure Ω) [IsProbabilityMeasure μ] {K : ℕ} (S : Fin K → Set Ω)
    (hS : ∀ i, MeasurableSet (S i)) :
    1 - ∑ i, μ.real (S i) ≤ μ.real (⋃ i, S i)ᶜ := by
  have hm : MeasurableSet (⋃ i, S i) := MeasurableSet.iUnion hS
  rw [measureReal_compl hm, probReal_univ]
  have := measureReal_iUnion_fintype_le (μ := μ) S
  linarith

/-- Equality in the union bound when the shields are pairwise disjoint. -/
theorem cap_union_exact_of_disjoint (μ : Measure Ω) [IsProbabilityMeasure μ] {K : ℕ}
    (S : Fin K → Set Ω) (hS : ∀ i, MeasurableSet (S i)) (hd : Pairwise (Function.onFun Disjoint S)) :
    μ.real (⋃ i, S i)ᶜ = 1 - ∑ i, μ.real (S i) := by
  have hm : MeasurableSet (⋃ i, S i) := MeasurableSet.iUnion hS
  rw [measureReal_compl hm, probReal_univ, measureReal_iUnion_fintype hd hS]

/-- **Accessible-measure floor with cap fractions.** If shield `i` has `μ`-measure
`(1 - cos αᵢ)/2` (modelling assumption: `μ` uniform on the sphere and `S i` a cap of half-angle `αᵢ`),
then `1 - ∑ (1 - cos αᵢ)/2 ≤ μ(unshielded)`. -/
theorem glycan_shield_floor (μ : Measure Ω) [IsProbabilityMeasure μ] {K : ℕ}
    (S : Fin K → Set Ω) (hS : ∀ i, MeasurableSet (S i)) (α : Fin K → ℝ)
    (hcap : ∀ i, μ.real (S i) = (1 - Real.cos (α i)) / 2) :
    1 - ∑ i, (1 - Real.cos (α i)) / 2 ≤ μ.real (⋃ i, S i)ᶜ := by
  have := cap_union_bound μ S hS
  simpa [hcap] using this

end Shields

/-- **Cleft clearance.** In a real normed space with atom centers `a₁, a₂`, radii `R₁, R₂ > 0` and
probe radius `r > 0`: some probe center `c` on the segment `[a₁, a₂]` has its open ball disjoint
from both atom balls iff `R₁ + R₂ + 2 r ≤ dist a₁ a₂`. -/
theorem steric_probe_wall {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [Nontrivial E]
    {a₁ a₂ : E} {R₁ R₂ r : ℝ} (hR₁ : 0 < R₁) (hR₂ : 0 < R₂) (hr : 0 < r) :
    (∃ c ∈ segment ℝ a₁ a₂, Disjoint (ball a₁ R₁) (ball c r) ∧ Disjoint (ball a₂ R₂) (ball c r)) ↔
      R₁ + R₂ + 2 * r ≤ dist a₁ a₂ := by
  constructor
  · rintro ⟨c, hc, h1, h2⟩
    rw [disjoint_ball_ball_iff hR₁ hr] at h1
    rw [disjoint_ball_ball_iff hR₂ hr] at h2
    have hsum := dist_add_dist_of_mem_segment hc
    rw [dist_comm a₂ c] at h2
    linarith
  · intro h
    set D := dist a₁ a₂ with hD
    have hDpos : 0 < D := by linarith
    set t : ℝ := (R₁ + r) / D with ht
    have ht0 : 0 ≤ t := by positivity
    have ht1 : t ≤ 1 := by rw [ht, div_le_one hDpos]; linarith
    refine ⟨AffineMap.lineMap a₁ a₂ t, lineMap_mem_segment ℝ a₁ a₂ ⟨ht0, ht1⟩, ?_, ?_⟩
    · rw [disjoint_ball_ball_iff hR₁ hr, dist_comm, dist_lineMap_left, Real.norm_eq_abs,
        abs_of_nonneg ht0, ht]
      rw [div_mul_cancel₀ _ hDpos.ne']
    · rw [disjoint_ball_ball_iff hR₂ hr, dist_comm, dist_lineMap_right, Real.norm_eq_abs,
        abs_of_nonneg (by linarith : 0 ≤ 1 - t), ht]
      have : (1 - (R₁ + r) / D) * D = D - (R₁ + r) := by field_simp
      rw [← hD, this]
      linarith

/-- Arithmetic of the assumed linear model `ΔG = -γ · BSA` (`γ > 0`): trivial, included only to
record the sign convention. -/
theorem solv_bsa_monotone {γ bsa₁ bsa₂ : ℝ} (hγ : 0 < γ) (h12 : bsa₁ < bsa₂) :
    (-γ * bsa₂) - (-γ * bsa₁) = -γ * (bsa₂ - bsa₁) ∧ -γ * bsa₂ < -γ * bsa₁ := by
  refine ⟨by ring, by nlinarith⟩

end Formal.Biophysics.GlycanShield
