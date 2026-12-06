import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Solvent-Accessible Surface Inflation, Glycan-Shield Solid Angles, and Steric Probe Exclusion

Five exact macromolecular surface-accessibility and glycan-shielding theorems:
1. `probe_radius_area`: Rolling a spherical probe of radius `r_p > 0` over an atom sphere of
   radius `R > 0` expands accessible surface area by exact factor `(1 + r_p / R)^2 > 1`.
2. `glycan_cone_solid`: A circular glycan shielding cone of half-angle `α ∈ (0, π)` occludes
   exact spherical solid angle `Ω(α) = 2 π (1 - cos α) ∈ (0, 4 π)`, strictly increasing in `α`
   with hemisphere fraction `1 / 2` at `α = π / 2`.
3. `multi_glycan_floor`: `K` glycan shields with occluded areas `A_i ≥ 0` on a target surface
   of area `A_tot > 0` leave unshielded area `A_free` obeying union-bound lower floor
   `A_tot - ∑ A_i ≤ A_free` whenever `A_tot ≤ A_free + ∑ A_i`.
4. `steric_probe_wall`: A cleft of clear width `d_gap ≥ 0` between two flanking atoms admits a
   spherical probe of radius `r_p > 0` iff `2 r_p ≤ d_gap`; strictly buried iff `d_gap < 2 r_p`.
5. `solv_bsa_monotone`: Under linear hydrophobic solvation transfer `ΔG = -γ * BSA` (`γ > 0`),
   buried surface area `0 ≤ BSA_1 < BSA_2` strictly strengthens binding (`ΔG_2 < ΔG_1`) by
   exact increment `γ * (BSA_2 - BSA_1)`.
-/

namespace Formal.Biophysics.GlycanShield

open scoped BigOperators

/-- **Theorem 1 (Lee–Richards Rolling-Probe Accessible Surface Area Inflation).**
For atom radius `R > 0` and solvent probe radius `r_p > 0`:
`4 * π * (R + r_p)^2 / (4 * π * R^2) = (1 + r_p / R)^2 > 1`. -/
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

/-- **Theorem 2 (Glycan Shielding Cone Solid-Angle Occlusion & Hemisphere Law).**
For cone half-angle `α ∈ (0, π)`:
(a) Occluded solid angle `Ω(α) = 2 * π * (1 - cos α)` lies strictly in `(0, 4 * π)`;
(b) Fractional sphere coverage `f(α) = (1 - cos α) / 2` satisfies `f(π / 2) = 1 / 2`;
(c) Strict monotonicity: `0 ≤ α₁ < α₂ ≤ π → Ω(α₁) < Ω(α₂)`. -/
theorem glycan_cone_solid {α α₁ α₂ : ℝ}
    (hα0 : 0 < α) (hαpi : α < Real.pi)
    (h10 : 0 ≤ α₁) (h12 : α₁ < α₂) (h2pi : α₂ ≤ Real.pi) :
    let Ω : ℝ → ℝ := fun t => 2 * Real.pi * (1 - Real.cos t)
    0 < Ω α ∧ Ω α < 4 * Real.pi ∧
      (1 - Real.cos (Real.pi / 2)) / 2 = 1 / 2 ∧
      Ω α₁ < Ω α₂ := by
  intro Ω
  have hpi : 0 < Real.pi := Real.pi_pos
  have hcos_lt1 : Real.cos α < 1 := by
    have h := Real.strictAntiOn_cos ⟨le_refl 0, le_of_lt hpi⟩ ⟨le_of_lt hα0, le_of_lt hαpi⟩ hα0
    simpa [Real.cos_zero] using h
  have hcos_gt : -1 < Real.cos α := by
    have h := Real.strictAntiOn_cos ⟨le_of_lt hα0, le_of_lt hαpi⟩ ⟨le_of_lt hpi, le_refl Real.pi⟩ hαpi
    simpa [Real.cos_pi] using h
  have hmono : Real.cos α₂ < Real.cos α₁ :=
    Real.strictAntiOn_cos ⟨h10, le_trans (le_of_lt h12) h2pi⟩ ⟨le_trans h10 (le_of_lt h12), h2pi⟩ h12
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp [Ω]; nlinarith
  · dsimp [Ω]; nlinarith
  · rw [Real.cos_pi_div_two]; norm_num
  · dsimp [Ω]; nlinarith

/-- **Theorem 3 (Multi-Glycan Union-Bound Residual Accessible Surface Floor).**
If `K` glycan patches with areas `A : Fin K → ℝ` (`0 ≤ A i`) leave unshielded area `A_free`
satisfying the covering inequality `A_tot ≤ A_free + ∑ i, A i`, then
`A_tot - ∑ i, A i ≤ A_free`, and if `∑ i, A i < A_tot`, strictly positive accessible area
`0 < A_free` is guaranteed. -/
theorem multi_glycan_floor {K : ℕ} (A : Fin K → ℝ) {Atot Afree : ℝ}
    (hcov : Atot ≤ Afree + ∑ i : Fin K, A i) :
    Atot - (∑ i : Fin K, A i) ≤ Afree ∧ ((∑ i : Fin K, A i) < Atot → 0 < Afree) := by
  refine ⟨by linarith, fun hlt => by linarith⟩

/-- **Theorem 4 (Steric Cleft Probe-Clearance Accessibility Wall).**
For two flanking atoms at center distance `D` with radii `R₁, R₂` and cleft clearance
`d_gap = D - (R₁ + R₂)`, a spherical probe of radius `r_p > 0` fits through the cleft
(`2 * r_p ≤ d_gap`) iff `R₁ + R₂ + 2 * r_p ≤ D` (strictly occluded iff `D < R₁ + R₂ + 2 * r_p`). -/
theorem steric_probe_wall {D R₁ R₂ rp : ℝ} :
    (2 * rp ≤ D - (R₁ + R₂) ↔ R₁ + R₂ + 2 * rp ≤ D) ∧
    (D - (R₁ + R₂) < 2 * rp ↔ D < R₁ + R₂ + 2 * rp) := by
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩,
    ⟨fun h => by linarith, fun h => by linarith⟩⟩

/-- **Theorem 5 (Hydrophobic Buried-Surface-Area Solvation Transfer Monotonicity).**
For surface tension `γ > 0` and buried surface areas `BSA₁ < BSA₂`, solvation free energy
`ΔG(BSA) = -γ * BSA` improves strictly by exact decrement `ΔG(BSA₂) - ΔG(BSA₁) = -γ * (BSA₂ - BSA₁) < 0`. -/
theorem solv_bsa_monotone {γ bsa₁ bsa₂ : ℝ} (hγ : 0 < γ) (h12 : bsa₁ < bsa₂) :
    (-γ * bsa₂) - (-γ * bsa₁) = -γ * (bsa₂ - bsa₁) ∧ -γ * bsa₂ < -γ * bsa₁ := by
  refine ⟨by ring, by nlinarith⟩

end Formal.Biophysics.GlycanShield
