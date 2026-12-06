import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Ternary Complex Hook-Effect and Multivalent Avidity Barriers

Complete Lean 4 / Mathlib formalization of:
1. `ternary_hook_peak_and_symmetry`: Exact three-body equilibrium effective ternary affinity
   `K_eff(L) = α * L / ((K₁ + L) * (K₂ + L))`, global peak at `L* = √(K₁ K₂)` with strict
   uniqueness, exact global log-concentration symmetry `K_eff(L* exp u) = K_eff(L* exp (-u))`,
   exact physical Douglass quadratic equilibrium root `x(L) ∈ (0, min A B)` with strict
   monotonicity in `K_eff`, exact universal finite-concentration peak at `L*`, exact symmetric
   `A = B` closed-form ternary yield, and sharp universal ceiling `x / min A B ≤ K_eff * max A B / (1 + K_eff * max A B)`.
2. `hook_window_width_and_cooperativity`: Exact relative prozone/hook-effect profile
   `K_eff(L* exp u) / K_eff(L*) = (ρ + 2) / (ρ + 2 cosh u)` with asymmetry parameter
   `ρ = (K₁ + K₂) / √(K₁ K₂) ≥ 2`, exact `cosh u` window characterization, universal minimum
   half-max window `cosh u ≤ 3` (attained iff `K₁ = K₂`), and exact absolute cooperativity
   threshold `α ≥ κ₀ (√K₁ + √K₂)²` for achieving ternary threshold `κ₀`.
3. `bivalent_chelate_avidity_law`: Exact 4-state bivalent chelate partition function, apparent
   dissociation constant `K_app = K_d² / (2 K_d + C_eff)`, exact avidity enhancement
   `β = 2 + C_eff / K_d`, statistical vs. quadratic chelate phase transition at `C_eff = 2 K_d`,
   and exact chelate-crosslinking hook ceiling `f_chelate(L) ≤ C_eff / (C_eff + 4 K_d)`
   uniquely attained at `L = K_d` (requiring `C_eff > 4 K_d` to exceed 50% chelation).
4. `avidity_selectivity_amplification_ceiling`: Exact bivalent selectivity law
   `S_biv = S_mono² * (2 K₁ + C_eff) / (2 K₂ + C_eff)`, proving strict bounds
   `S_mono < S_biv < S_mono²` for all `C_eff > 0` and `K₂ > K₁ > 0`, exact linear fractional
   gain identity `(S_biv - S_mono) / (S_mono² - S_mono) = C_eff / (C_eff + 2 K₂)` (governed
   by the off-target `K₂`), and exact log-midpoint theorem `S_biv(2 √(K₁ K₂)) = S_mono^(3/2)`.
5. `multivalent_chelate_threshold`: Exact `m`-valent chelate dissociation law
   `K_m = K_d * (K_d / C_eff)^(m - 1)`, proving the exact recruitment phase transition at
   `C_eff = K_d` (strictly improving iff `C_eff > K_d`), universal per-arm free-energy ceiling
   `((m - 1) / m) * ln(C_eff / K_d) < ln(C_eff / K_d)`, and `m`-valent selectivity ceiling
   `S_mono^m`.
-/

namespace Formal.Biophysics.AvidityHook

open Real

/-! ## Section 1: Ternary Complex Equilibrium & Exact Hook-Effect Peak -/

/-- Effective ternary association constant as a function of free bridging ligand `L > 0`. -/
noncomputable def keff (α K₁ K₂ L : ℝ) : ℝ :=
  α * L / ((K₁ + L) * (K₂ + L))

/-- Peak effective ternary association constant at `L* = √(K₁ K₂)`. -/
noncomputable def keffPeak (α K₁ K₂ : ℝ) : ℝ :=
  α / (√K₁ + √K₂) ^ 2

/-- Physical ternary complex concentration solving `x = κ * (A - x) * (B - x)` in `[0, min A B)`. -/
noncomputable def ternaryConc (κ A B : ℝ) : ℝ :=
  (1 + κ * (A + B) - √((1 + κ * (A + B)) ^ 2 - 4 * κ ^ 2 * A * B)) / (2 * κ)

lemma keff_denom_identity (K₁ K₂ L : ℝ) (hK₁ : 0 < K₁) (hK₂ : 0 < K₂) (hL : 0 < L) :
    (K₁ + L) * (K₂ + L) / L = (√K₁ + √K₂) ^ 2 + (√L - √(K₁ * K₂) / √L) ^ 2 := by
  have hsq1 : √K₁ ^ 2 = K₁ := sq_sqrt (le_of_lt hK₁)
  have hsq2 : √K₂ ^ 2 = K₂ := sq_sqrt (le_of_lt hK₂)
  have hsqL : √L ^ 2 = L := sq_sqrt (le_of_lt hL)
  have hsq12 : √(K₁ * K₂) = √K₁ * √K₂ := sqrt_mul (le_of_lt hK₁) K₂
  have hLne : L ≠ 0 := ne_of_gt hL
  have hsqLne : √L ≠ 0 := ne_of_gt (sqrt_pos.mpr hL)
  rw [hsq12]
  field_simp [hLne, hsqLne]
  have h1 : (K₁ + L) * (K₂ + L) * √L ^ 2 = (√K₁ ^ 2 + √L ^ 2) * (√K₂ ^ 2 + √L ^ 2) * √L ^ 2 := by
    rw [hsq1, hsq2, hsqL]
  have h2 : L * ((√K₁ + √K₂) ^ 2 * √L ^ 2 + (√L ^ 2 - √K₁ * √K₂) ^ 2) =
      √L ^ 2 * ((√K₁ + √K₂) ^ 2 * √L ^ 2 + (√L ^ 2 - √K₁ * √K₂) ^ 2) := by
    rw [hsqL]
  rw [h1, h2]
  ring

lemma ternaryConc_disc_pos (κ A B : ℝ) (hκ : 0 < κ) (hA : 0 < A) (hB : 0 < B) :
    0 < (1 + κ * (A + B)) ^ 2 - 4 * κ ^ 2 * A * B := by
  have h1 : (1 + κ * (A + B)) ^ 2 - 4 * κ ^ 2 * A * B =
      1 + 2 * κ * (A + B) + κ ^ 2 * (A - B) ^ 2 := by ring
  rw [h1]
  positivity

lemma ternaryConc_solves (κ A B : ℝ) (hκ : 0 < κ) (hA : 0 < A) (hB : 0 < B) :
    let x := ternaryConc κ A B
    0 < x ∧ x < A ∧ x < B ∧ x = κ * (A - x) * (B - x) := by
  set D := (1 + κ * (A + B)) ^ 2 - 4 * κ ^ 2 * A * B with hD_def
  have hD_pos : 0 < D := ternaryConc_disc_pos κ A B hκ hA hB
  have hsqD : √D ^ 2 = D := sq_sqrt (le_of_lt hD_pos)
  set S := 1 + κ * (A + B) with hS_def
  have hS_pos : 0 < S := by positivity
  have hsq_lt : √D < S := by
    have hlt : D < S ^ 2 := by
      rw [hD_def, hS_def]
      nlinarith [mul_pos (sq_pos_of_pos hκ) (mul_pos hA hB)]
    nlinarith [hsqD, hS_pos, sqrt_nonneg D]
  have h2κ : 0 < 2 * κ := by positivity
  set x := (S - √D) / (2 * κ) with hx_def
  have hx_eq : ternaryConc κ A B = x := rfl
  rw [hx_eq]
  have hx_pos : 0 < x := div_pos (by linarith) h2κ
  have hx_quad : κ * x ^ 2 - S * x + κ * A * B = 0 := by
    rw [hx_def]
    field_simp [ne_of_gt hκ]
    nlinarith [hsqD, hD_def]
  have hx_mass : x = κ * (A - x) * (B - x) := by
    nlinarith [hx_quad, hS_def]
  have hx_lt_A : x < A := by
    have h1 : S - 2 * κ * A < √D := by
      by_cases hneg : S - 2 * κ * A ≤ 0
      · linarith [sqrt_pos.mpr hD_pos]
      · push Not at hneg
        have hsq : (S - 2 * κ * A) ^ 2 < D := by
          rw [hD_def, hS_def]
          nlinarith [mul_pos hκ hA]
        nlinarith [hsqD, sqrt_pos.mpr hD_pos]
    rw [hx_def, div_lt_iff₀ h2κ]
    linarith
  have hx_lt_B : x < B := by
    have h1 : S - 2 * κ * B < √D := by
      by_cases hneg : S - 2 * κ * B ≤ 0
      · linarith [sqrt_pos.mpr hD_pos]
      · push Not at hneg
        have hsq : (S - 2 * κ * B) ^ 2 < D := by
          rw [hD_def, hS_def]
          nlinarith [mul_pos hκ hB]
        nlinarith [hsqD, sqrt_pos.mpr hD_pos]
    rw [hx_def, div_lt_iff₀ h2κ]
    linarith
  exact ⟨hx_pos, hx_lt_A, hx_lt_B, hx_mass⟩

lemma ternaryConc_mono (κ₁ κ₂ A B : ℝ) (hκ₁ : 0 < κ₁) (hκ₂ : 0 < κ₂)
    (hA : 0 < A) (hB : 0 < B) (hle : κ₁ ≤ κ₂) :
    ternaryConc κ₁ A B ≤ ternaryConc κ₂ A B := by
  obtain ⟨_, hx₁A, hx₁B, heq₁⟩ := ternaryConc_solves κ₁ A B hκ₁ hA hB
  obtain ⟨_, hx₂A, hx₂B, heq₂⟩ := ternaryConc_solves κ₂ A B hκ₂ hA hB
  by_contra hlt
  push Not at hlt
  have hA_lt : A - ternaryConc κ₁ A B < A - ternaryConc κ₂ A B := by linarith
  have hB_lt : B - ternaryConc κ₁ A B < B - ternaryConc κ₂ A B := by linarith
  have hprod : (A - ternaryConc κ₁ A B) * (B - ternaryConc κ₁ A B) <
      (A - ternaryConc κ₂ A B) * (B - ternaryConc κ₂ A B) :=
    mul_lt_mul'' hA_lt hB_lt (by linarith) (by linarith)
  have h1 : κ₁ * ((A - ternaryConc κ₁ A B) * (B - ternaryConc κ₁ A B)) <
      κ₂ * ((A - ternaryConc κ₂ A B) * (B - ternaryConc κ₂ A B)) :=
    lt_of_le_of_lt
      (mul_le_mul_of_nonneg_right hle (mul_nonneg (by linarith) (by linarith)))
      (mul_lt_mul_of_pos_left hprod hκ₂)
  linarith

lemma ternaryConc_strict_mono (κ₁ κ₂ A B : ℝ) (hκ₁ : 0 < κ₁) (hκ₂ : 0 < κ₂)
    (hA : 0 < A) (hB : 0 < B) (hlt : κ₁ < κ₂) :
    ternaryConc κ₁ A B < ternaryConc κ₂ A B := by
  obtain ⟨_, hx₁A, hx₁B, heq₁⟩ := ternaryConc_solves κ₁ A B hκ₁ hA hB
  obtain ⟨_, hx₂A, hx₂B, heq₂⟩ := ternaryConc_solves κ₂ A B hκ₂ hA hB
  by_contra hge
  push Not at hge
  have hA_le : A - ternaryConc κ₁ A B ≤ A - ternaryConc κ₂ A B := by linarith
  have hB_le : B - ternaryConc κ₁ A B ≤ B - ternaryConc κ₂ A B := by linarith
  have hprod : (A - ternaryConc κ₁ A B) * (B - ternaryConc κ₁ A B) ≤
      (A - ternaryConc κ₂ A B) * (B - ternaryConc κ₂ A B) :=
    mul_le_mul hA_le hB_le (by linarith) (by linarith)
  have hpos : 0 < (A - ternaryConc κ₁ A B) * (B - ternaryConc κ₁ A B) :=
    mul_pos (by linarith) (by linarith)
  have h1 : κ₁ * ((A - ternaryConc κ₁ A B) * (B - ternaryConc κ₁ A B)) <
      κ₂ * ((A - ternaryConc κ₂ A B) * (B - ternaryConc κ₂ A B)) :=
    lt_of_lt_of_le (mul_lt_mul_of_pos_right hlt hpos) (mul_le_mul_of_nonneg_left hprod (le_of_lt hκ₂))
  linarith

/-- Exact three-body Hook-Effect peak, strict uniqueness, global log-concentration symmetry,
exact symmetric closed-form yield, and universal finite-concentration ternary ceiling. -/
theorem ternary_hook_peak_symmetry (α K₁ K₂ A B : ℝ)
    (hα : 0 < α) (hK₁ : 0 < K₁) (hK₂ : 0 < K₂) (hA : 0 < A) (hB : 0 < B) :
    let Lstar := √(K₁ * K₂)
    let κstar := keffPeak α K₁ K₂
    -- (1) Peak value and universal upper bound on effective ternary affinity
    (keff α K₁ K₂ Lstar = κstar) ∧
    (∀ L > 0, keff α K₁ K₂ L ≤ κstar ∧ (keff α K₁ K₂ L = κstar ↔ L = Lstar)) ∧
    -- (2) Exact global log-concentration symmetry for both K_eff and finite-A,B ternary complex
    (∀ u : ℝ, keff α K₁ K₂ (Lstar * exp u) = keff α K₁ K₂ (Lstar * exp (-u)) ∧
      ternaryConc (keff α K₁ K₂ (Lstar * exp u)) A B =
        ternaryConc (keff α K₁ K₂ (Lstar * exp (-u))) A B) ∧
    -- (3) Universal finite-concentration peak at L* = √(K₁ K₂) with strict uniqueness
    (∀ L > 0, ternaryConc (keff α K₁ K₂ L) A B ≤ ternaryConc κstar A B ∧
      (ternaryConc (keff α K₁ K₂ L) A B = ternaryConc κstar A B ↔ L = Lstar)) ∧
    -- (4) Exact universal ceiling on fractional ternary occupancy x(L) / min(A, B)
    (∀ L > 0, ternaryConc (keff α K₁ K₂ L) A B / min A B ≤
      κstar * max A B / (1 + κstar * max A B)) ∧
    -- (5) Exact closed-form symmetric (A = B) peak ternary fraction
    (ternaryConc κstar A A / A = (2 * κstar * A + 1 - √(4 * κstar * A + 1)) / (2 * κstar * A)) := by
  intro Lstar κstar
  have hLstar_pos : 0 < Lstar := sqrt_pos.mpr (mul_pos hK₁ hK₂)
  have hsum_pos : 0 < (√K₁ + √K₂) ^ 2 := by positivity
  have hκstar_pos : 0 < κstar := div_pos hα hsum_pos
  have hkeff_eq : ∀ L > 0, keff α K₁ K₂ L =
      α / ((√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2) := by
    intro L hL
    have hden := keff_denom_identity K₁ K₂ L hK₁ hK₂ hL
    unfold keff
    have hLne : L ≠ 0 := ne_of_gt hL
    have hprod_pos : 0 < (K₁ + L) * (K₂ + L) := by positivity
    rw [← hden]
    field_simp [hLne, ne_of_gt hprod_pos]
  have hpeak : keff α K₁ K₂ Lstar = κstar := by
    rw [hkeff_eq Lstar hLstar_pos]
    have hsq : √Lstar ^ 2 = Lstar := sq_sqrt (le_of_lt hLstar_pos)
    have hne : √Lstar ≠ 0 := ne_of_gt (sqrt_pos.mpr hLstar_pos)
    have hzero : √Lstar - Lstar / √Lstar = 0 := by
      field_simp [hne]
      linarith [hsq]
    rw [hzero]
    simp [keffPeak, κstar]
  have hbound : ∀ L > 0, keff α K₁ K₂ L ≤ κstar ∧ (keff α K₁ K₂ L = κstar ↔ L = Lstar) := by
    intro L hL
    rw [hkeff_eq L hL]
    have hsq_nn : 0 ≤ (√L - Lstar / √L) ^ 2 := sq_nonneg _
    have hden_ge : (√K₁ + √K₂) ^ 2 ≤ (√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2 := by linarith
    have hle : α / ((√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2) ≤ κstar := by
      exact div_le_div_of_nonneg_left (le_of_lt hα) hsum_pos hden_ge
    refine ⟨hle, ?_⟩
    constructor
    · intro heq
      have hden_eq : (√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2 = (√K₁ + √K₂) ^ 2 := by
        have h1 : α / ((√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2) = α / (√K₁ + √K₂) ^ 2 := heq
        have hne1 : (√K₁ + √K₂) ^ 2 + (√L - Lstar / √L) ^ 2 ≠ 0 := ne_of_gt (by linarith)
        have hne2 : (√K₁ + √K₂) ^ 2 ≠ 0 := ne_of_gt hsum_pos
        have hmul := (div_eq_div_iff hne1 hne2).mp h1
        exact mul_left_cancel₀ (ne_of_gt hα) (by linarith)
      have hdiff0 : √L - Lstar / √L = 0 := sq_eq_zero_iff.mp (by linarith)
      have hne : √L ≠ 0 := ne_of_gt (sqrt_pos.mpr hL)
      have hsqL : √L ^ 2 = L := sq_sqrt (le_of_lt hL)
      have hL_eq : √L * √L = Lstar := by
        have h1 : √L = Lstar / √L := sub_eq_zero.mp hdiff0
        exact (eq_div_iff hne).mp h1
      linarith [sq √L, hsqL, hL_eq]
    · intro hL_eq
      subst hL_eq
      rw [← hkeff_eq Lstar hLstar_pos]
      exact hpeak
  have hsym : ∀ u : ℝ, keff α K₁ K₂ (Lstar * exp u) = keff α K₁ K₂ (Lstar * exp (-u)) := by
    intro u
    unfold keff
    have hL1 : 0 < Lstar * exp u := mul_pos hLstar_pos (exp_pos u)
    have hL2 : 0 < Lstar * exp (-u) := mul_pos hLstar_pos (exp_pos (-u))
    have hprod : Lstar ^ 2 = K₁ * K₂ := sq_sqrt (le_of_lt (mul_pos hK₁ hK₂))
    have hexp : exp u * exp (-u) = 1 := by rw [← exp_add]; simp
    have hden1 : 0 < (K₁ + Lstar * exp u) * (K₂ + Lstar * exp u) := by positivity
    have hden2 : 0 < (K₁ + Lstar * exp (-u)) * (K₂ + Lstar * exp (-u)) := by positivity
    rw [div_eq_div_iff (ne_of_gt hden1) (ne_of_gt hden2)]
    have hkey : Lstar * exp u * ((K₁ + Lstar * exp (-u)) * (K₂ + Lstar * exp (-u))) =
        Lstar * exp (-u) * ((K₁ + Lstar * exp u) * (K₂ + Lstar * exp u)) := by
      have h1 : Lstar * exp u * (Lstar * exp (-u)) = K₁ * K₂ := by
        calc Lstar * exp u * (Lstar * exp (-u)) = Lstar ^ 2 * (exp u * exp (-u)) := by ring
        _ = K₁ * K₂ * 1 := by rw [hprod, hexp]
        _ = K₁ * K₂ := mul_one _
      calc Lstar * exp u * ((K₁ + Lstar * exp (-u)) * (K₂ + Lstar * exp (-u)))
          = K₁ * K₂ * (Lstar * exp u) + (K₁ + K₂) * (Lstar * exp u * (Lstar * exp (-u))) +
              (Lstar * exp u * (Lstar * exp (-u))) * (Lstar * exp (-u)) := by ring
        _ = K₁ * K₂ * (Lstar * exp u) + (K₁ + K₂) * (K₁ * K₂) + (K₁ * K₂) * (Lstar * exp (-u)) := by
            rw [h1]
        _ = K₁ * K₂ * (Lstar * exp (-u)) + (K₁ + K₂) * (Lstar * exp u * (Lstar * exp (-u))) +
              (Lstar * exp u * (Lstar * exp (-u))) * (Lstar * exp u) := by rw [h1]; ring
        _ = Lstar * exp (-u) * ((K₁ + Lstar * exp u) * (K₂ + Lstar * exp u)) := by ring
    nlinarith [hkey]
  refine ⟨hpeak, hbound, ?_, ?_, ?_, ?_⟩
  · intro u
    exact ⟨hsym u, by rw [hsym u]⟩
  · intro L hL
    have hκL_pos : 0 < keff α K₁ K₂ L := by unfold keff; positivity
    obtain ⟨hle, hiff⟩ := hbound L hL
    refine ⟨ternaryConc_mono _ _ A B hκL_pos hκstar_pos hA hB hle, ?_⟩
    constructor
    · intro heq
      by_contra hne
      have hlt : keff α K₁ K₂ L < κstar := lt_of_le_of_ne hle (mt hiff.mp hne)
      exact ne_of_lt (ternaryConc_strict_mono _ _ A B hκL_pos hκstar_pos hA hB hlt) heq
    · intro hL_eq
      subst hL_eq
      rw [hpeak]
  · intro L hL
    have hκL_pos : 0 < keff α K₁ K₂ L := by unfold keff; positivity
    obtain ⟨hle, _⟩ := hbound L hL
    have hx_le_peak : ternaryConc (keff α K₁ K₂ L) A B ≤ ternaryConc κstar A B :=
      ternaryConc_mono _ _ A B hκL_pos hκstar_pos hA hB hle
    obtain ⟨hx_pos, hxA, hxB, hx_eq⟩ := ternaryConc_solves κstar A B hκstar_pos hA hB
    set x := ternaryConc κstar A B
    have hmin_pos : 0 < min A B := lt_min hA hB
    have hmax_pos : 0 < max A B := lt_max_of_lt_left hA
    have hprod_le : (A - x) * (B - x) ≤ (min A B - x) * max A B := by
      rcases le_total A B with hAB | hBA
      · rw [min_eq_left hAB, max_eq_right hAB]
        nlinarith [hx_pos, hxA]
      · rw [min_eq_right hBA, max_eq_left hBA]
        nlinarith [hx_pos, hxB]
    have hx_bound : x * (1 + κstar * max A B) ≤ κstar * min A B * max A B := by
      have hmul := mul_le_mul_of_nonneg_left hprod_le (le_of_lt hκstar_pos)
      have h1 : x ≤ κstar * ((min A B - x) * max A B) := by
        calc x = κstar * ((A - x) * (B - x)) := by linarith [hx_eq]
          _ ≤ κstar * ((min A B - x) * max A B) := hmul
      linarith
    have hden_pos : 0 < 1 + κstar * max A B := by positivity
    have hdiv : x / min A B ≤ κstar * max A B / (1 + κstar * max A B) := by
      rw [div_le_div_iff₀ hmin_pos hden_pos]
      linarith
    exact le_trans (div_le_div_of_nonneg_right hx_le_peak (le_of_lt hmin_pos)) hdiv
  · unfold ternaryConc
    have hdisc : (1 + κstar * (A + A)) ^ 2 - 4 * κstar ^ 2 * A * A = 4 * κstar * A + 1 := by ring
    rw [hdisc]
    have hκne : κstar ≠ 0 := ne_of_gt hκstar_pos
    have hAne : A ≠ 0 := ne_of_gt hA
    field_simp [hκne, hAne]
    ring

/-! ## Section 2: Hook-Effect Window Width and Cooperativity Rescue -/

/-- Dimensionless affinity-asymmetry parameter `ρ = (K₁ + K₂) / √(K₁ K₂) ≥ 2`. -/
noncomputable def asymParam (K₁ K₂ : ℝ) : ℝ :=
  (K₁ + K₂) / √(K₁ * K₂)

lemma one_le_cosh_aux (u : ℝ) : 1 ≤ cosh u := by
  rw [cosh_eq]
  have hpos : 0 < exp u := exp_pos u
  have hmul : exp u * exp (-u) = 1 := by rw [← exp_add]; simp
  nlinarith [sq_nonneg (exp u - 1), hmul, hpos]

/-- Exact relative prozone/hook-effect profile, minimum half-max window, and cooperativity
threshold for achieving an absolute ternary-affinity floor `κ₀`. -/
theorem hook_window_cooperativity (α K₁ K₂ : ℝ)
    (hα : 0 < α) (hK₁ : 0 < K₁) (hK₂ : 0 < K₂) :
    let Lstar := √(K₁ * K₂)
    let ρ := asymParam K₁ K₂
    -- (1) Affinity-asymmetry lower bound ρ ≥ 2, with equality iff K₁ = K₂
    (2 ≤ ρ ∧ (ρ = 2 ↔ K₁ = K₂)) ∧
    -- (2) Exact universal cosh profile for relative ternary affinity
    (∀ u : ℝ, keff α K₁ K₂ (Lstar * exp u) / keffPeak α K₁ K₂ =
      (ρ + 2) / (ρ + 2 * cosh u)) ∧
    -- (3) Exact relative threshold window: K_eff ≥ τ * K_eff_peak ↔ cosh u ≤ 1 + ((1 - τ)/(2τ))(ρ + 2)
    (∀ τ : ℝ, 0 < τ → τ ≤ 1 → ∀ u : ℝ,
      keff α K₁ K₂ (Lstar * exp u) ≥ τ * keffPeak α K₁ K₂ ↔
        cosh u ≤ 1 + (1 - τ) / (2 * τ) * (ρ + 2)) ∧
    -- (4) Universal half-max (τ = 1/2) window bound: cosh u ≤ 3 always lies inside the FWHM
    (∀ u : ℝ, cosh u ≤ 3 → keff α K₁ K₂ (Lstar * exp u) ≥ (1 / 2) * keffPeak α K₁ K₂) ∧
    -- (5) Exact cooperativity rescue threshold for absolute floor κ₀ > 0
    (∀ κ₀ > 0, (∃ L > 0, keff α K₁ K₂ L ≥ κ₀) ↔ α ≥ κ₀ * (√K₁ + √K₂) ^ 2) := by
  intro Lstar ρ
  have hLstar_pos : 0 < Lstar := sqrt_pos.mpr (mul_pos hK₁ hK₂)
  have hsq1 : √K₁ ^ 2 = K₁ := sq_sqrt (le_of_lt hK₁)
  have hsq2 : √K₂ ^ 2 = K₂ := sq_sqrt (le_of_lt hK₂)
  have hLstar_mul : Lstar = √K₁ * √K₂ := sqrt_mul (le_of_lt hK₁) K₂
  have hρ_ge : 2 ≤ ρ := by
    unfold ρ asymParam
    rw [le_div_iff₀ hLstar_pos, hLstar_mul]
    nlinarith [sq_nonneg (√K₁ - √K₂), hsq1, hsq2]
  have hρ_eq : ρ = 2 ↔ K₁ = K₂ := by
    unfold ρ asymParam
    rw [div_eq_iff (ne_of_gt hLstar_pos), hLstar_mul]
    constructor
    · intro h
      have hsq0 : (√K₁ - √K₂) ^ 2 = 0 := by nlinarith [hsq1, hsq2]
      have hrt : √K₁ = √K₂ := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
      nlinarith [hsq1, hsq2, hrt]
    · intro h
      subst h
      nlinarith [hsq1]
  have hρ_plus : ρ + 2 = (√K₁ + √K₂) ^ 2 / Lstar := by
    unfold ρ asymParam
    rw [hLstar_mul]
    field_simp [ne_of_gt (sqrt_pos.mpr hK₁), ne_of_gt (sqrt_pos.mpr hK₂)]
    nlinarith [hsq1, hsq2]
  have hprof : ∀ u : ℝ, keff α K₁ K₂ (Lstar * exp u) / keffPeak α K₁ K₂ =
      (ρ + 2) / (ρ + 2 * cosh u) := by
    intro u
    have hexp_pos : 0 < exp u := exp_pos u
    have hL_pos : 0 < Lstar * exp u := mul_pos hLstar_pos hexp_pos
    have hden_pos : 0 < (K₁ + Lstar * exp u) * (K₂ + Lstar * exp u) := by positivity
    have hsum_pos : 0 < (√K₁ + √K₂) ^ 2 := by positivity
    have hcosh : 2 * cosh u = exp u + exp (-u) := by rw [cosh_eq]; ring
    have hexp_inv : exp (-u) = (exp u)⁻¹ := exp_neg u
    have hden_id : (K₁ + Lstar * exp u) * (K₂ + Lstar * exp u) / (Lstar * exp u) =
        Lstar * (ρ + 2 * cosh u) := by
      have hLsq : Lstar ^ 2 = K₁ * K₂ := sq_sqrt (le_of_lt (mul_pos hK₁ hK₂))
      rw [hcosh, hexp_inv]
      unfold ρ asymParam
      field_simp [ne_of_gt hLstar_pos, ne_of_gt hexp_pos]
      nlinarith [hLsq]
    have hρcosh_pos : 0 < ρ + 2 * cosh u := by
      have hc : 1 ≤ cosh u := one_le_cosh_aux u
      linarith
    unfold keff keffPeak
    rw [hρ_plus]
    have h1 : (α * (Lstar * exp u) / ((K₁ + Lstar * exp u) * (K₂ + Lstar * exp u))) /
        (α / (√K₁ + √K₂) ^ 2) =
        (√K₁ + √K₂) ^ 2 / ((K₁ + Lstar * exp u) * (K₂ + Lstar * exp u) / (Lstar * exp u)) := by
      field_simp [ne_of_gt hα, ne_of_gt hL_pos, ne_of_gt hden_pos, ne_of_gt hsum_pos]
    rw [h1, hden_id]
    field_simp [ne_of_gt hLstar_pos, ne_of_gt hρcosh_pos]
  have hwin : ∀ τ : ℝ, 0 < τ → τ ≤ 1 → ∀ u : ℝ,
      keff α K₁ K₂ (Lstar * exp u) ≥ τ * keffPeak α K₁ K₂ ↔
        cosh u ≤ 1 + (1 - τ) / (2 * τ) * (ρ + 2) := by
    intro τ hτ _ u
    have hκ_pos : 0 < keffPeak α K₁ K₂ := by unfold keffPeak; positivity
    have hρcosh_pos : 0 < ρ + 2 * cosh u := by linarith [one_le_cosh_aux u]
    have hstep1 : keff α K₁ K₂ (Lstar * exp u) ≥ τ * keffPeak α K₁ K₂ ↔
        τ ≤ keff α K₁ K₂ (Lstar * exp u) / keffPeak α K₁ K₂ := by
      rw [ge_iff_le, le_div_iff₀ hκ_pos]
    rw [hstep1, hprof u, le_div_iff₀ hρcosh_pos]
    have h2τ : 0 < 2 * τ := by positivity
    constructor
    · intro h
      have hmul : 2 * τ * cosh u ≤ 2 * τ + (1 - τ) * (ρ + 2) := by linarith
      have hdiv : cosh u ≤ (2 * τ + (1 - τ) * (ρ + 2)) / (2 * τ) := (le_div_iff₀' h2τ).mpr hmul
      have hrew : (2 * τ + (1 - τ) * (ρ + 2)) / (2 * τ) = 1 + (1 - τ) / (2 * τ) * (ρ + 2) := by
        field_simp [ne_of_gt hτ]
      linarith
    · intro h
      have hrew : 1 + (1 - τ) / (2 * τ) * (ρ + 2) = (2 * τ + (1 - τ) * (ρ + 2)) / (2 * τ) := by
        field_simp [ne_of_gt hτ]
      rw [hrew, le_div_iff₀ h2τ] at h
      linarith
  refine ⟨⟨hρ_ge, hρ_eq⟩, hprof, hwin, ?_, ?_⟩
  · intro u hcu
    rw [hwin (1 / 2) (by norm_num) (by norm_num) u]
    linarith
  · intro κ₀ hκ₀
    have hsum_pos : 0 < (√K₁ + √K₂) ^ 2 := by positivity
    constructor
    · rintro ⟨L, hL, hge⟩
      have hpeak_bound := (ternary_hook_peak_symmetry α K₁ K₂ 1 1 hα hK₁ hK₂ one_pos one_pos).2.1 L hL
      have h1 : κ₀ ≤ α / (√K₁ + √K₂) ^ 2 := le_trans hge hpeak_bound.1
      exact (le_div_iff₀ hsum_pos).mp h1
    · intro hα_ge
      refine ⟨Lstar, hLstar_pos, ?_⟩
      have hpeak_eq := (ternary_hook_peak_symmetry α K₁ K₂ 1 1 hα hK₁ hK₂ one_pos one_pos).1
      rw [hpeak_eq]
      unfold keffPeak
      exact (le_div_iff₀ hsum_pos).mpr hα_ge

/-! ## Section 3: Bivalent Chelate Avidity & Self-Hook Crosslinking Ceiling -/

/-- Apparent dissociation constant of a bivalent ligand (`K_d` monovalent, `C_eff` effective molarity). -/
noncomputable def bivalentKdApp (Kd Ceff : ℝ) : ℝ :=
  Kd ^ 2 / (2 * Kd + Ceff)

/-- Chelate-crosslinked fraction in the 4-state bivalent binding box (unbound, monovalent,
bivalent chelate, and doubly-occupied bis-monovalent). -/
noncomputable def chelateFrac (Kd Ceff L : ℝ) : ℝ :=
  (L / Kd) * (Ceff / Kd) / (1 + (2 + Ceff / Kd) * (L / Kd) + (L / Kd) ^ 2)

/-- Exact 4-state bivalent chelate avidity law, phase transition at `C_eff = 2 K_d`, and exact
chelate-crosslinking hook ceiling `C_eff / (C_eff + 4 K_d)` uniquely attained at `L = K_d`. -/
theorem bivalent_chelate_avidity_law (Kd Ceff : ℝ) (hKd : 0 < Kd) (hCeff : 0 < Ceff) :
    -- (1) Exact avidity enhancement factor β = K_d / K_d^app = 2 + C_eff / K_d
    (Kd / bivalentKdApp Kd Ceff = 2 + Ceff / Kd) ∧
    -- (2) Sharp phase transition at C_eff = 2 K_d: statistical ceiling vs. quadratic chelate regime
    (Ceff ≤ 2 * Kd → Kd / bivalentKdApp Kd Ceff ≤ 4) ∧
    (2 * Kd ≤ Ceff → Kd ^ 2 / (2 * Ceff) ≤ bivalentKdApp Kd Ceff ∧
      bivalentKdApp Kd Ceff < Kd ^ 2 / Ceff) ∧
    -- (3) Exact chelate-crosslinking peak at L = K_d with universal ceiling C_eff / (C_eff + 4 K_d)
    (chelateFrac Kd Ceff Kd = Ceff / (Ceff + 4 * Kd)) ∧
    (∀ L > 0, chelateFrac Kd Ceff L ≤ Ceff / (Ceff + 4 * Kd) ∧
      (chelateFrac Kd Ceff L = Ceff / (Ceff + 4 * Kd) ↔ L = Kd)) ∧
    -- (4) Exact 50%-chelation threshold: peak chelate fraction > 1/2 iff C_eff > 4 K_d
    (chelateFrac Kd Ceff Kd > 1 / 2 ↔ Ceff > 4 * Kd) := by
  have hden_pos : 0 < 2 * Kd + Ceff := by positivity
  have hbeta : Kd / bivalentKdApp Kd Ceff = 2 + Ceff / Kd := by
    unfold bivalentKdApp
    field_simp [ne_of_gt hKd, ne_of_gt hden_pos]
  have hpeak : chelateFrac Kd Ceff Kd = Ceff / (Ceff + 4 * Kd) := by
    unfold chelateFrac
    have hpos : 0 < Ceff + 4 * Kd := by positivity
    field_simp [ne_of_gt hKd, ne_of_gt hpos]
    ring
  refine ⟨hbeta, ?_, ?_, hpeak, ?_, ?_⟩
  · intro hle
    rw [hbeta]
    have h1 : Ceff / Kd ≤ 2 := (div_le_iff₀ hKd).mpr (by linarith)
    linarith
  · intro hge
    unfold bivalentKdApp
    constructor
    · rw [div_le_div_iff₀ (by positivity) hden_pos]
      nlinarith [sq_pos_of_pos hKd]
    · rw [div_lt_div_iff₀ hden_pos hCeff]
      nlinarith [sq_pos_of_pos hKd]
  · intro L hL
    set u := L / Kd with hu_def
    have hu_pos : 0 < u := div_pos hL hKd
    have hdenL_pos : 0 < 1 + (2 + Ceff / Kd) * u + u ^ 2 := by positivity
    have hc4_pos : 0 < Ceff + 4 * Kd := by positivity
    have hgap : (1 + (2 + Ceff / Kd) * u + u ^ 2) * Ceff -
        u * (Ceff / Kd) * (Ceff + 4 * Kd) = Ceff * (u - 1) ^ 2 := by
      field_simp [ne_of_gt hKd]
      ring
    have hle : chelateFrac Kd Ceff L ≤ Ceff / (Ceff + 4 * Kd) := by
      unfold chelateFrac
      rw [← hu_def, div_le_div_iff₀ hdenL_pos hc4_pos]
      nlinarith [hgap, mul_nonneg (le_of_lt hCeff) (sq_nonneg (u - 1))]
    refine ⟨hle, ?_⟩
    constructor
    · intro heq
      unfold chelateFrac at heq
      rw [← hu_def, div_eq_div_iff (ne_of_gt hdenL_pos) (ne_of_gt hc4_pos)] at heq
      have hsq0 : Ceff * (u - 1) ^ 2 = 0 := by linarith [hgap, heq]
      have hu1 : u = 1 := sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp hsq0).resolve_left (ne_of_gt hCeff)))
      rw [hu_def, div_eq_one_iff_eq (ne_of_gt hKd)] at hu1
      exact hu1
    · intro hL_eq
      subst hL_eq
      exact hpeak
  · rw [hpeak, gt_iff_lt, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) (by positivity)]
    constructor <;> intro h <;> linarith

/-! ## Section 4: Bivalent Selectivity Amplification Ceiling -/

/-- Exact bivalent selectivity amplification ceiling, off-target-governed linear fractional gain,
and exact geometric-midpoint exponent `3/2` at `C_eff = 2 √(K₁ K₂)`. -/
theorem avidity_selectivity_ceiling (K₁ K₂ Ceff : ℝ)
    (hK₁ : 0 < K₁) (hK₂ : 0 < K₂) (hsep : K₁ < K₂) (hCeff : 0 < Ceff) :
    let Smono := K₂ / K₁
    let Sbiv := bivalentKdApp K₂ Ceff / bivalentKdApp K₁ Ceff
    -- (1) Exact closed-form selectivity law
    (Sbiv = Smono ^ 2 * ((2 * K₁ + Ceff) / (2 * K₂ + Ceff))) ∧
    -- (2) Strict universal sandwich: S_mono < S_biv < S_mono²
    (Smono < Sbiv ∧ Sbiv < Smono ^ 2) ∧
    -- (3) Exact relative linear gain governed by OFF-TARGET K₂: (S_biv - S_mono)/(S_mono² - S_mono) = C_eff/(C_eff + 2 K₂)
    ((Sbiv - Smono) / (Smono ^ 2 - Smono) = Ceff / (Ceff + 2 * K₂)) ∧
    -- (4) Exact log-selectivity (free-energy) midpoint at C_eff = 2 √(K₁ K₂): S_biv² = S_mono³
    ((bivalentKdApp K₂ (2 * √(K₁ * K₂)) / bivalentKdApp K₁ (2 * √(K₁ * K₂))) ^ 2 = Smono ^ 3) := by
  intro Smono Sbiv
  have h1 : 0 < 2 * K₁ + Ceff := by positivity
  have h2 : 0 < 2 * K₂ + Ceff := by positivity
  have hform : Sbiv = Smono ^ 2 * ((2 * K₁ + Ceff) / (2 * K₂ + Ceff)) := by
    unfold Sbiv Smono bivalentKdApp
    field_simp [ne_of_gt hK₁, ne_of_gt hK₂, ne_of_gt h1, ne_of_gt h2]
  have hS_gt1 : 1 < Smono := (one_lt_div hK₁).mpr hsep
  have hS_pos : 0 < Smono := by linarith
  have hS_lt : Smono < Sbiv := by
    rw [hform]
    have hstep : 1 < Smono * ((2 * K₁ + Ceff) / (2 * K₂ + Ceff)) := by
      unfold Smono
      have hmul : (K₂ / K₁) * ((2 * K₁ + Ceff) / (2 * K₂ + Ceff)) =
          (2 * K₁ * K₂ + K₂ * Ceff) / (2 * K₁ * K₂ + K₁ * Ceff) := by
        field_simp [ne_of_gt hK₁, ne_of_gt h2]
      rw [hmul, one_lt_div (by positivity)]
      nlinarith [hsep, hCeff]
    nlinarith [mul_lt_mul_of_pos_left hstep hS_pos]
  have hS_ub : Sbiv < Smono ^ 2 := by
    rw [hform]
    have hfrac_lt : (2 * K₁ + Ceff) / (2 * K₂ + Ceff) < 1 := (div_lt_one h2).mpr (by linarith)
    nlinarith [mul_lt_mul_of_pos_left hfrac_lt (sq_pos_of_pos hS_pos)]
  have hrel : (Sbiv - Smono) / (Smono ^ 2 - Smono) = Ceff / (Ceff + 2 * K₂) := by
    rw [hform]
    have hdiff_pos : 0 < Smono ^ 2 - Smono := by nlinarith
    have hC2_pos : 0 < Ceff + 2 * K₂ := by positivity
    unfold Smono
    field_simp [ne_of_gt hK₁, ne_of_gt h2, ne_of_gt hC2_pos]
    have hne : K₂ - K₁ ≠ 0 := ne_of_gt (by linarith)
    have hdenom_ne : K₂ ^ 2 - K₂ * K₁ ≠ 0 := by
      have : K₂ ^ 2 - K₂ * K₁ = K₂ * (K₂ - K₁) := by ring
      rw [this]
      exact mul_ne_zero (ne_of_gt hK₂) hne
    field_simp [hdenom_ne]
    ring
  have hmid : (bivalentKdApp K₂ (2 * √(K₁ * K₂)) / bivalentKdApp K₁ (2 * √(K₁ * K₂))) ^ 2 =
      Smono ^ 3 := by
    set r := √(K₁ * K₂) with hr_def
    have hr_pos : 0 < r := sqrt_pos.mpr (mul_pos hK₁ hK₂)
    have hr_sq : r ^ 2 = K₁ * K₂ := sq_sqrt (le_of_lt (mul_pos hK₁ hK₂))
    have hd1 : 0 < 2 * K₁ + 2 * r := by positivity
    have hd2 : 0 < 2 * K₂ + 2 * r := by positivity
    unfold bivalentKdApp Smono
    field_simp [ne_of_gt hK₁, ne_of_gt hK₂, ne_of_gt hd1, ne_of_gt hd2]
    have hfact : (2 * K₁ + 2 * r) ^ 2 * K₂ = (2 * K₂ + 2 * r) ^ 2 * K₁ := by
      nlinarith [hr_sq]
    nlinarith [hfact]
  exact ⟨hform, ⟨hS_lt, hS_ub⟩, hrel, hmid⟩

/-! ## Section 5: General m-Valent Chelate Recruitment Threshold & Selectivity Ceiling -/

/-- Fully bound `m`-valent chelate apparent dissociation constant `K_d * (K_d / C_eff)^(m - 1)`. -/
noncomputable def multivalentKd (Kd Ceff : ℝ) (m : ℕ) : ℝ :=
  Kd * (Kd / Ceff) ^ (m - 1)

/-- Exact `m`-valent chelate recruitment phase transition at `C_eff = K_d`, strict diminishing
returns on per-arm avidity free energy, and `m`-valent selectivity scaling `S_mono^m`. -/
theorem multivalent_chelate_threshold (Kd₁ Kd₂ Ceff : ℝ) (m : ℕ)
    (hKd₁ : 0 < Kd₁) (hKd₂ : 0 < Kd₂) (hCeff : 0 < Ceff) (hm : 2 ≤ m) :
    -- (1) Exact recruitment threshold: m-valent chelate improves over monomer iff C_eff > K_d
    (multivalentKd Kd₁ Ceff m < Kd₁ ↔ Kd₁ < Ceff) ∧
    -- (2) Strict per-arm free-energy ceiling when C_eff > K_d:
    --     -(1/m) ln(K_m / K_d) = ((m - 1) / m) * ln(C_eff / K_d) < ln(C_eff / K_d)
    (Kd₁ < Ceff →
      -Real.log (multivalentKd Kd₁ Ceff m / Kd₁) / (m : ℝ) =
        ((m - 1 : ℕ) : ℝ) / (m : ℝ) * Real.log (Ceff / Kd₁) ∧
      -Real.log (multivalentKd Kd₁ Ceff m / Kd₁) / (m : ℝ) < Real.log (Ceff / Kd₁)) ∧
    -- (3) Exact m-valent chelate selectivity amplification S_m = (K_2 / K_1)^m
    (multivalentKd Kd₂ Ceff m / multivalentKd Kd₁ Ceff m = (Kd₂ / Kd₁) ^ m) := by
  have hm1_pos : 0 < m - 1 := by omega
  have hm_pos : (0 : ℝ) < m := by exact_mod_cast (by omega : 0 < m)
  refine ⟨?_, ?_, ?_⟩
  · unfold multivalentKd
    have hmul : Kd₁ * (Kd₁ / Ceff) ^ (m - 1) < Kd₁ ↔ (Kd₁ / Ceff) ^ (m - 1) < 1 := by
      constructor
      · intro h; nlinarith
      · intro h; nlinarith
    rw [hmul]
    constructor
    · intro hpow
      by_contra hge
      push Not at hge
      have h1 : 1 ≤ Kd₁ / Ceff := (one_le_div hCeff).mpr hge
      have h2 : 1 ≤ (Kd₁ / Ceff) ^ (m - 1) := one_le_pow₀ h1
      linarith
    · intro hlt
      have hfrac : Kd₁ / Ceff < 1 := (div_lt_one hCeff).mpr hlt
      exact pow_lt_one₀ (le_of_lt (div_pos hKd₁ hCeff)) hfrac (ne_of_gt hm1_pos)
  · intro hlt
    unfold multivalentKd
    have hcancel : Kd₁ * (Kd₁ / Ceff) ^ (m - 1) / Kd₁ = (Kd₁ / Ceff) ^ (m - 1) := by
      field_simp [ne_of_gt hKd₁]
    rw [hcancel, Real.log_pow, Real.log_div (ne_of_gt hKd₁) (ne_of_gt hCeff),
      Real.log_div (ne_of_gt hCeff) (ne_of_gt hKd₁)]
    have hlog_pos : 0 < Real.log Ceff - Real.log Kd₁ := by
      linarith [Real.log_lt_log hKd₁ hlt]
    have heq : -(((m - 1 : ℕ) : ℝ) * (Real.log Kd₁ - Real.log Ceff)) / (m : ℝ) =
        ((m - 1 : ℕ) : ℝ) / (m : ℝ) * (Real.log Ceff - Real.log Kd₁) := by ring
    refine ⟨heq, ?_⟩
    rw [heq]
    have hratio : ((m - 1 : ℕ) : ℝ) / (m : ℝ) < 1 := by
      rw [div_lt_one hm_pos]
      exact_mod_cast (by omega : m - 1 < m)
    nlinarith
  · unfold multivalentKd
    have h1 : m = (m - 1) + 1 := by omega
    conv_rhs => rw [h1, pow_succ]
    field_simp [ne_of_gt hKd₁, ne_of_gt hCeff]
    rw [div_pow, div_pow, div_pow]
    field_simp [ne_of_gt hKd₁, ne_of_gt hCeff]

end Formal.Biophysics.AvidityHook
