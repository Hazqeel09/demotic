import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Floor.Defs
import Mathlib.Algebra.Order.Round
import Mathlib.Data.Int.Log
import Mathlib.Tactic

/-!
# Floating-point rounding: Higham's product bound, a finite-precision format model, and grids

This module contains

* Part A: real-analysis lemmas used in rounding-error analysis
  (`higham_gamma_error_bound`, `two_stage_error_recurrence`, `contractive_fixed_point_err`),
  which are statements about real numbers `δ_k`, `e_s` and are not tied to a rounding model;
* Part B: statements on an **abstract uniform grid** `u ℤ` (`uniform_grid_stagnation`,
  `double_vs_single_grid_rounding`). "ULP" there is just the grid spacing, not an IEEE quantity;
* Part C: a model of a binary/radix-`β` floating-point format with precision `p` and exponent
  range `[emin, emax]` (`FPFormat`), round-to-nearest with arbitrary tie-breaking (`IsRN`), and
  proofs in that model of the standard model `fl(x) = x (1 + δ)`, `|δ| ≤ β^(1-p)/2`
  (Higham 2002, Theorem 2.2), stagnation of a sum below half the local spacing, the error of a
  floating-point product (Higham 2002, §3.1) and the relative error of double rounding.
  Overflow, infinities, NaNs, signed zeros, subnormal-range relative error and
  hardware tie rules are out of scope; the normal range used is `[β^(emin-1), β^(emax-1))`.
-/

namespace Formal.Stats.PrecisionDrift

open scoped BigOperators

/-- **Theorem 1 (Higham, Lemma 3.1, case `ρ_k = +1`).**
If `|δ k| ≤ u` for all `k : Fin K`, `0 ≤ u`, and `K * u < 1`, then
`|(∏ k : Fin K, (1 + δ k)) - 1| ≤ (K * u) / (1 - K * u)`. -/
theorem higham_gamma_error_bound (K : ℕ) (δ : Fin K → ℝ) {u : ℝ} (hu : 0 ≤ u)
    (hδ : ∀ k : Fin K, |δ k| ≤ u) (hKu : (K : ℝ) * u < 1) :
    |(∏ k : Fin K, (1 + δ k)) - 1| ≤ ((K : ℝ) * u) / (1 - (K : ℝ) * u) := by
  induction K with
  | zero =>
    simp
  | succ m ih =>
    have hmu : (m : ℝ) * u < 1 := by
      have hm_le : (m : ℝ) ≤ ((m + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ m
      nlinarith
    have hih := ih (fun k => δ k.castSucc) (fun k => hδ k.castSucc) hmu
    rw [Fin.prod_univ_castSucc]
    set P : ℝ := ∏ k : Fin m, (1 + δ k.castSucc)
    set d : ℝ := δ (Fin.last m)
    have hd : |d| ≤ u := hδ (Fin.last m)
    have hsplit : P * (1 + d) - 1 = (P - 1) * (1 + d) + d := by ring
    have h1d : |1 + d| ≤ 1 + u := by
      calc |1 + d| ≤ |1| + |d| := abs_add_le 1 d
        _ = 1 + |d| := by norm_num
        _ ≤ 1 + u := by linarith
    have hden_m : 0 < 1 - (m : ℝ) * u := sub_pos.mpr hmu
    have hden_s : 0 < 1 - ((m + 1 : ℕ) : ℝ) * u := sub_pos.mpr hKu
    have hstep1 : |P * (1 + d) - 1| ≤ |P - 1| * (1 + u) + u := by
      rw [hsplit]
      calc |(P - 1) * (1 + d) + d| ≤ |(P - 1) * (1 + d)| + |d| := abs_add_le _ _
        _ = |P - 1| * |1 + d| + |d| := by rw [abs_mul]
        _ ≤ |P - 1| * (1 + u) + u := by
          have := mul_le_mul_of_nonneg_left h1d (abs_nonneg (P - 1))
          linarith
    have hstep2 : |P - 1| * (1 + u) + u ≤ (((m + 1 : ℕ) : ℝ) * u) / (1 - (m : ℝ) * u) := by
      have hmul : |P - 1| * (1 + u) ≤ ((m : ℝ) * u / (1 - (m : ℝ) * u)) * (1 + u) :=
        mul_le_mul_of_nonneg_right hih (by linarith)
      have halg : ((m : ℝ) * u / (1 - (m : ℝ) * u)) * (1 + u) + u =
          (((m + 1 : ℕ) : ℝ) * u) / (1 - (m : ℝ) * u) := by
        push_cast
        field_simp [ne_of_gt hden_m]
        ring
      linarith
    have hstep3 : (((m + 1 : ℕ) : ℝ) * u) / (1 - (m : ℝ) * u) ≤
        (((m + 1 : ℕ) : ℝ) * u) / (1 - ((m + 1 : ℕ) : ℝ) * u) := by
      apply div_le_div_of_nonneg_left
      · positivity
      · exact hden_s
      · push_cast; linarith
    linarith

/-- **Theorem 2 (Two-stage error recurrence unrolled).**
In a two-stage pipeline with initial trunk error `e 0 ≤ ε₁` followed by `S` iterative steps
satisfying `e (s + 1) ≤ L s * e s + u₂ * M s` (`0 ≤ L s`, `0 ≤ u₂`, `0 ≤ M s`), the final error
obeys the amplification bound
`e S ≤ ε₁ * (∏ j < S, L j) + u₂ * ∑ s < S, M s * (∏ j ∈ [s + 1, S), L j)`. -/
theorem two_stage_error_recurrence (S : ℕ) (e L M : ℕ → ℝ) {ε₁ u₂ : ℝ}
    (h0 : e 0 ≤ ε₁) (hL : ∀ s, 0 ≤ L s)
    (hstep : ∀ s, s < S → e (s + 1) ≤ L s * e s + u₂ * M s) :
    e S ≤ ε₁ * (∏ j ∈ Finset.range S, L j) +
      u₂ * ∑ s ∈ Finset.range S, M s * (∏ j ∈ Finset.Ico (s + 1) S, L j) := by
  induction S with
  | zero =>
    simp [h0]
  | succ k ih =>
    have hih := ih (fun s hs => hstep s (Nat.lt_succ_of_lt hs))
    have hk := hstep k (Nat.lt_succ_self k)
    have hmul : L k * e k ≤ L k * (ε₁ * (∏ j ∈ Finset.range k, L j) +
        u₂ * ∑ s ∈ Finset.range k, M s * (∏ j ∈ Finset.Ico (s + 1) k, L j)) :=
      mul_le_mul_of_nonneg_left hih (hL k)
    have hprod_top : ∏ j ∈ Finset.range (k + 1), L j = (∏ j ∈ Finset.range k, L j) * L k :=
      Finset.prod_range_succ L k
    have hsum_top : ∑ s ∈ Finset.range (k + 1), M s * (∏ j ∈ Finset.Ico (s + 1) (k + 1), L j) =
        L k * (∑ s ∈ Finset.range k, M s * (∏ j ∈ Finset.Ico (s + 1) k, L j)) + M k := by
      rw [Finset.sum_range_succ, Finset.Ico_self, Finset.prod_empty, mul_one, Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro s hs
      have hs_lt : s < k := Finset.mem_range.mp hs
      rw [Finset.prod_Ico_succ_top (Nat.succ_le_of_lt hs_lt)]
      ring
    rw [hprod_top, hsum_top]
    linarith

/-- **Theorem 3 (Stagnation on an abstract uniform grid).**
If a uniform grid `u ℤ` (an abstract model, not an IEEE format) has spacing `u > 0` around a representable value `w` and an
update satisfies `|Δ| < u / 2`, then `w + Δ` is strictly closer to `w` than to EVERY other grid
point `w + k * u` (`k : ℤ, k ≠ 0`). Consequently, round-to-nearest absorbs `Δ` to zero. -/
theorem uniform_grid_stagnation (w u Δ : ℝ) (hu : 0 < u) (hΔ : |Δ| < u / 2) :
    ∀ k : ℤ, k ≠ 0 → |(w + Δ) - w| < |(w + Δ) - (w + (k : ℝ) * u)| := by
  intro k hk
  have hk1 : (1 : ℝ) ≤ |(k : ℝ)| := by
    have hk_int : (1 : ℤ) ≤ |k| := Int.one_le_abs hk
    exact_mod_cast hk_int
  have hku : u ≤ |(k : ℝ) * u| := by
    rw [abs_mul, abs_of_pos hu]
    nlinarith
  have hrev : |(k : ℝ) * u| - |Δ| ≤ |(w + Δ) - (w + (k : ℝ) * u)| := by
    have heq : (w + Δ) - (w + (k : ℝ) * u) = -((k : ℝ) * u - Δ) := by ring
    rw [heq, abs_neg]
    exact abs_sub_abs_le_abs_sub ((k : ℝ) * u) Δ
  have hlhs : |(w + Δ) - w| = |Δ| := by ring_nf
  rw [hlhs]
  linarith

/-- **Theorem 4 (Contractive error recurrence).**
If `0 ≤ ρ < 1`, `0 ≤ η`, and `e (k + 1) ≤ ρ * e k + η` for all `k`, then for every `K : ℕ`,
`e K ≤ ρ ^ K * e 0 + ((1 - ρ ^ K) / (1 - ρ)) * η` and `e K ≤ ρ ^ K * e 0 + η / (1 - ρ)`. -/
theorem contractive_fixed_point_err (e : ℕ → ℝ) {ρ η : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hη : 0 ≤ η) (hstep : ∀ k, e (k + 1) ≤ ρ * e k + η) (K : ℕ) :
    e K ≤ ρ ^ K * e 0 + ((1 - ρ ^ K) / (1 - ρ)) * η ∧
      e K ≤ ρ ^ K * e 0 + η / (1 - ρ) := by
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hρ1
  have hmain : e K ≤ ρ ^ K * e 0 + ((1 - ρ ^ K) / (1 - ρ)) * η := by
    induction K with
    | zero =>
      simp
    | succ m ih =>
      have hm := hstep m
      have hmul : ρ * e m ≤ ρ * (ρ ^ m * e 0 + ((1 - ρ ^ m) / (1 - ρ)) * η) :=
        mul_le_mul_of_nonneg_left ih hρ0
      have halg : ρ * (ρ ^ m * e 0 + ((1 - ρ ^ m) / (1 - ρ)) * η) + η =
          ρ ^ (m + 1) * e 0 + ((1 - ρ ^ (m + 1)) / (1 - ρ)) * η := by
        rw [pow_succ']
        field_simp [ne_of_gt h1ρ]
        ring
      linarith
  refine ⟨hmain, ?_⟩
  have hpow_nn : 0 ≤ ρ ^ K := pow_nonneg hρ0 K
  have hfrac : (1 - ρ ^ K) / (1 - ρ) ≤ 1 / (1 - ρ) :=
    div_le_div_of_nonneg_right (by linarith) (le_of_lt h1ρ)
  have hmul : ((1 - ρ ^ K) / (1 - ρ)) * η ≤ (1 / (1 - ρ)) * η :=
    mul_le_mul_of_nonneg_right hfrac hη
  have heq : (1 / (1 - ρ)) * η = η / (1 - ρ) := by ring
  linarith

/-- **Theorem 5 (Double rounding on abstract grids).**
(a) Single rounding to spacing `Δ > 0` always achieves error `≤ Δ / 2`.
(b) Two-stage rounding (first with error `≤ δ / 2`, then with error `≤ Δ / 2`) satisfies
    total error `≤ (Δ + δ) / 2`.
(c) Whenever `0 < δ`, there exist reals `x, x₁, x₂` with `|x₁ - x| ≤ δ / 2` and
    `|x₂ - x₁| ≤ Δ / 2` attaining `|x₂ - x| = (Δ + δ) / 2 > Δ / 2`. (Here `x₁, x₂` satisfy only the
    error bounds, they are not asserted to be nearest grid points; see `double_rounding_grid_witness`
    for a witness with genuine round-to-nearest steps on nested grids.) -/
theorem double_vs_single_grid_rounding {Δ δ : ℝ} (hΔ : 0 < Δ) (hδ : 0 < δ) :
    (∀ x : ℝ, ∃ k : ℤ, |x - (k : ℝ) * Δ| ≤ Δ / 2) ∧
    (∀ x x₁ x₂ : ℝ, |x₁ - x| ≤ δ / 2 → |x₂ - x₁| ≤ Δ / 2 → |x₂ - x| ≤ (Δ + δ) / 2) ∧
    (∃ x x₁ x₂ : ℝ, |x₁ - x| ≤ δ / 2 ∧ |x₂ - x₁| ≤ Δ / 2 ∧
      |x₂ - x| = (Δ + δ) / 2 ∧ Δ / 2 < |x₂ - x|) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x
    refine ⟨round (x / Δ), ?_⟩
    have hround : |x / Δ - (round (x / Δ) : ℝ)| ≤ 1 / 2 := abs_sub_round (x / Δ)
    have heq : x - (round (x / Δ) : ℝ) * Δ = (x / Δ - (round (x / Δ) : ℝ)) * Δ := by
      field_simp [ne_of_gt hΔ]
    rw [heq, abs_mul, abs_of_pos hΔ]
    nlinarith
  · intro x x₁ x₂ h1 h2
    calc |x₂ - x| = |(x₂ - x₁) + (x₁ - x)| := by ring_nf
      _ ≤ |x₂ - x₁| + |x₁ - x| := abs_add_le _ _
      _ ≤ Δ / 2 + δ / 2 := by linarith
      _ = (Δ + δ) / 2 := by ring
  · refine ⟨Δ / 2 - δ / 2, Δ / 2, Δ, ?_, ?_, ?_, ?_⟩
    · have : Δ / 2 - (Δ / 2 - δ / 2) = δ / 2 := by ring
      rw [this, abs_of_pos (by linarith)]
    · have : Δ - Δ / 2 = Δ / 2 := by ring
      rw [this, abs_of_pos (by linarith)]
    · have : Δ - (Δ / 2 - δ / 2) = (Δ + δ) / 2 := by ring
      rw [this, abs_of_pos (by linarith)]
    · have : Δ - (Δ / 2 - δ / 2) = (Δ + δ) / 2 := by ring
      rw [this, abs_of_pos (by linarith)]
      linarith

/-- **Double rounding on nested abstract grids, with genuine round-to-nearest steps.**
Let `M ≥ 1`, fine spacing `δ > 0` and coarse spacing `Δ = 2 M δ`. For `x = Δ/2 - δ/2`, the
real `x₁ = Δ/2` is a nearest point of the fine grid `δ ℤ` to `x`, the real `x₂ = Δ` is a nearest
point of the coarse grid `Δ ℤ` to `x₁` (both are ties), and `|x₂ - x| = (Δ + δ)/2`, whereas
the single rounding of `x` to `Δ ℤ` has error at most `Δ/2`. Only attainable with ties. -/
theorem double_rounding_grid_witness {δ : ℝ} (hδ : 0 < δ) (M : ℕ) (hM : 1 ≤ M) :
    let Δ : ℝ := 2 * M * δ
    let x : ℝ := Δ / 2 - δ / 2
    let x₁ : ℝ := Δ / 2
    let x₂ : ℝ := Δ
    (∀ j : ℤ, |x - x₁| ≤ |x - (j : ℝ) * δ|) ∧ (∃ k : ℤ, x₁ = (k : ℝ) * δ) ∧
    (∀ j : ℤ, |x₁ - x₂| ≤ |x₁ - (j : ℝ) * Δ|) ∧ |x₂ - x| = (Δ + δ) / 2 ∧
    (∃ k : ℤ, |x - (k : ℝ) * Δ| ≤ Δ / 2) := by
  intro Δ x x₁ x₂
  have hM1 : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hΔ : 0 < Δ := by positivity
  refine ⟨?_, ⟨M, ?_⟩, ?_, ?_, ?_⟩
  · intro j
    have hx : x - x₁ = -(δ / 2) := by simp only [x, x₁]; ring
    rw [hx, abs_neg, abs_of_pos (by positivity)]
    have : x - (j : ℝ) * δ = ((M : ℝ) - 1 / 2 - j) * δ := by simp only [x, Δ]; ring
    rw [this, abs_mul, abs_of_pos hδ]
    have hj : (j : ℝ) ≤ (M : ℝ) - 1 ∨ (M : ℝ) ≤ j := by
      rcases le_or_gt j ((M : ℤ) - 1) with h | h
      · left; exact_mod_cast (by omega : j ≤ (M : ℤ) - 1)
      · right; exact_mod_cast (by omega : (M : ℤ) ≤ j)
    have : (1 : ℝ) / 2 ≤ |(M : ℝ) - 1 / 2 - j| := by
      rcases hj with h | h
      · rw [abs_of_nonneg (by linarith)]; linarith
      · rw [abs_of_nonpos (by linarith)]; linarith
    nlinarith
  · simp only [x₁, Δ]; push_cast; ring
  · intro j
    have hx : x₁ - x₂ = -(Δ / 2) := by simp only [x₁, x₂]; ring
    rw [hx, abs_neg, abs_of_pos (by positivity)]
    have : x₁ - (j : ℝ) * Δ = (1 / 2 - j) * Δ := by simp only [x₁]; ring
    rw [this, abs_mul, abs_of_pos hΔ]
    have : (1 : ℝ) / 2 ≤ |1 / 2 - (j : ℝ)| := by
      rcases le_or_gt j 0 with h | h
      · have : (j : ℝ) ≤ 0 := by exact_mod_cast h
        rw [abs_of_nonneg (by linarith)]; linarith
      · have : (1 : ℝ) ≤ j := by exact_mod_cast h
        rw [abs_of_nonpos (by linarith)]; linarith
    nlinarith
  · have : x₂ - x = (Δ + δ) / 2 := by simp only [x, x₂]; ring
    rw [this, abs_of_pos (by positivity)]
  · refine ⟨round (x / Δ), ?_⟩
    have hround : |x / Δ - (round (x / Δ) : ℝ)| ≤ 1 / 2 := abs_sub_round (x / Δ)
    have heq : x - (round (x / Δ) : ℝ) * Δ = (x / Δ - (round (x / Δ) : ℝ)) * Δ := by
      field_simp
    rw [heq, abs_mul, abs_of_pos hΔ]
    nlinarith

/-! ## Part C: a floating-point format and round-to-nearest -/

/-- A radix-`β` floating-point format with `p` digits and exponent range `[emin, emax]`
(Higham 2002, §2.1): the finite numbers are `m β^(e-p)` with `|m| < β^p`, `emin ≤ e ≤ emax`
(normal and subnormal numbers). -/
structure FPFormat where
  β : ℕ
  p : ℕ
  emin : ℤ
  emax : ℤ
  two_le : 2 ≤ β
  p_pos : 1 ≤ p
  emin_le : emin ≤ emax

namespace FPFormat

variable (F : FPFormat)

/-- The finite numbers of the format. -/
def IsFloat (x : ℝ) : Prop :=
  ∃ m e : ℤ, |m| < (F.β : ℤ) ^ F.p ∧ F.emin ≤ e ∧ e ≤ F.emax ∧
    x = (m : ℝ) * (F.β : ℝ) ^ (e - (F.p : ℤ))

/-- `r` is a round-to-nearest of `x` in `F`: `r` is a finite number of `F` at least as close
to `x` as every finite number of `F`. Ties may be broken arbitrarily; there is no overflow
rule (inputs are restricted to the normal range where overflow cannot occur). -/
def IsRN (x r : ℝ) : Prop := F.IsFloat r ∧ ∀ y, F.IsFloat y → |x - r| ≤ |x - y|

/-- The unit roundoff `u = β^(1-p) / 2`. -/
noncomputable def u : ℝ := (F.β : ℝ) ^ (1 - (F.p : ℤ)) / 2

/-- The normal range `β^(emin-1) ≤ |x| < β^(emax-1)`. -/
def InNormal (x : ℝ) : Prop :=
  (F.β : ℝ) ^ (F.emin - 1) ≤ |x| ∧ |x| < (F.β : ℝ) ^ (F.emax - 1)

lemma one_lt_beta : (1 : ℝ) < F.β := by
  have := F.two_le
  exact_mod_cast (by omega : 1 < F.β)

lemma beta_pos : (0 : ℝ) < F.β := by linarith [F.one_lt_beta]

lemma u_nonneg : 0 ≤ F.u := by
  unfold u; have := zpow_pos F.beta_pos (1 - (F.p : ℤ)); positivity

/-- Near every number of the normal range there is a finite number within half the local
spacing `β^(k+1-p)`, where `β^k ≤ |x| < β^(k+1)`. -/
lemma exists_float_near {x : ℝ} (hx : F.InNormal x) :
    ∃ k : ℤ, (F.β : ℝ) ^ k ≤ |x| ∧ ∃ y, F.IsFloat y ∧ |x - y| ≤ (F.β : ℝ) ^ (k + 1 - (F.p : ℤ)) / 2 := by
  have hb := F.one_lt_beta
  have hb0 := F.beta_pos
  have hbn : 1 < F.β := by have := F.two_le; omega
  have hxpos : 0 < |x| := lt_of_lt_of_le (zpow_pos hb0 _) hx.1
  set k : ℤ := Int.log F.β |x| with hk
  have hk1 : (F.β : ℝ) ^ k ≤ |x| := Int.zpow_log_le_self hbn hxpos
  have hk2 : |x| < (F.β : ℝ) ^ (k + 1) := Int.lt_zpow_succ_log_self hbn |x|
  have hk_lo : F.emin ≤ k + 1 := by
    have h : (F.β : ℝ) ^ (F.emin - 1) < (F.β : ℝ) ^ (k + 1) := lt_of_le_of_lt hx.1 hk2
    have := (zpow_lt_zpow_iff_right₀ hb).mp h
    omega
  have hk_hi : k + 2 ≤ F.emax := by
    have h : (F.β : ℝ) ^ k < (F.β : ℝ) ^ (F.emax - 1) := lt_of_le_of_lt hk1 hx.2
    have := (zpow_lt_zpow_iff_right₀ hb).mp h
    omega
  refine ⟨k, hk1, ?_⟩
  set s : ℝ := (F.β : ℝ) ^ (k + 1 - (F.p : ℤ)) with hs
  have hs0 : 0 < s := zpow_pos hb0 _
  have hsp : (F.β : ℝ) ^ (k + 1) = (F.β : ℝ) ^ F.p * s := by
    rw [hs, ← zpow_natCast, ← zpow_add₀ (ne_of_gt hb0)]
    congr 1; ring
  set M : ℤ := round (x / s) with hM
  have hround : |x / s - (M : ℝ)| ≤ 1 / 2 := abs_sub_round (x / s)
  have hz : |x / s| < (F.β : ℝ) ^ F.p := by
    rw [abs_div, abs_of_pos hs0, div_lt_iff₀ hs0, ← hsp]; exact hk2
  have hMle : |M| ≤ (F.β : ℤ) ^ F.p := by
    by_contra hcon
    push Not at hcon
    have h1 : ((F.β : ℤ) ^ F.p + 1 : ℤ) ≤ |M| := by omega
    have h2 : (((F.β : ℤ) ^ F.p + 1 : ℤ) : ℝ) ≤ ((|M| : ℤ) : ℝ) := by exact_mod_cast h1
    push_cast at h2
    have h3 : |(M : ℝ)| ≤ |x / s| + |x / s - M| := by
      calc |(M : ℝ)| = |x / s - (x / s - M)| := by ring_nf
        _ ≤ |x / s| + |x / s - M| := by
          have := abs_sub (x / s) (x / s - M); simpa using this
    linarith
  have hy_err : |x - (M : ℝ) * s| ≤ s / 2 := by
    have : x - (M : ℝ) * s = (x / s - M) * s := by field_simp
    rw [this, abs_mul, abs_of_pos hs0]
    nlinarith
  refine ⟨(M : ℝ) * s, ?_, hy_err⟩
  by_cases hlt : |M| < (F.β : ℤ) ^ F.p
  · exact ⟨M, k + 1, hlt, hk_lo, by omega, rfl⟩
  · have heq : |M| = (F.β : ℤ) ^ F.p := le_antisymm hMle (not_lt.mp hlt)
    have hpm : (F.β : ℤ) ^ (F.p - 1) < (F.β : ℤ) ^ F.p := by
      apply pow_lt_pow_right₀ (by have := F.two_le; omega) (by have := F.p_pos; omega)
    have hbp : (F.β : ℝ) ^ (F.p - 1) * (F.β : ℝ) ^ (k + 2 - (F.p : ℤ)) =
        (F.β : ℝ) ^ (k + 1) := by
      rw [← zpow_natCast, ← zpow_add₀ (ne_of_gt hb0)]
      congr 1
      have := F.p_pos
      push_cast [Nat.cast_sub this]
      ring
    have hy_val : (F.β : ℝ) ^ F.p * s = (F.β : ℝ) ^ (k + 1) := hsp.symm
    rcases abs_choice M with hpos | hneg
    · have hMe : M = (F.β : ℤ) ^ F.p := by rw [← heq, hpos]
      refine ⟨(F.β : ℤ) ^ (F.p - 1), k + 2, ?_, by omega, hk_hi, ?_⟩
      · rw [abs_of_nonneg (by positivity)]; exact hpm
      · rw [hMe]; push_cast; rw [hy_val, ← hbp]
    · have hMe : M = -((F.β : ℤ) ^ F.p) := by
        have h1 : M = -|M| := by linarith [hneg]
        rw [h1, heq]
      refine ⟨-((F.β : ℤ) ^ (F.p - 1)), k + 2, ?_, by omega, hk_hi, ?_⟩
      · rw [abs_neg, abs_of_nonneg (by positivity)]; exact hpm
      · rw [hMe]; push_cast
        have : -(F.β : ℝ) ^ F.p * s = -((F.β : ℝ) ^ F.p * s) := by ring
        rw [this, hy_val, ← hbp]; ring

/-- **Standard model of rounding** (Higham 2002, Theorem 2.2) in the model `FPFormat`: if
`β^(emin-1) ≤ |x| < β^(emax-1)` and `r` is a round-to-nearest of `x`, then
`|r - x| ≤ u |x|` with `u = β^(1-p)/2`. -/
theorem rn_relative_error {x r : ℝ} (hx : F.InNormal x) (hr : F.IsRN x r) :
    |r - x| ≤ F.u * |x| := by
  obtain ⟨k, hk1, y, hy, hxy⟩ := F.exists_float_near hx
  have h1 : |x - r| ≤ |x - y| := hr.2 y hy
  have hb0 := F.beta_pos
  have hsp : (F.β : ℝ) ^ (k + 1 - (F.p : ℤ)) = (F.β : ℝ) ^ (1 - (F.p : ℤ)) * (F.β : ℝ) ^ k := by
    rw [← zpow_add₀ (ne_of_gt hb0)]; congr 1; ring
  have hu : 0 ≤ (F.β : ℝ) ^ (1 - (F.p : ℤ)) := (zpow_pos hb0 _).le
  have h2 : (F.β : ℝ) ^ (k + 1 - (F.p : ℤ)) / 2 ≤ F.u * |x| := by
    rw [hsp]; unfold u
    nlinarith [mul_le_mul_of_nonneg_left hk1 hu]
  rw [abs_sub_comm]
  linarith

/-- Standard model in the `δ`-form: `r = x (1 + δ)` with `|δ| ≤ u`. -/
theorem rn_standard_model {x r : ℝ} (hx : F.InNormal x) (hr : F.IsRN x r) :
    ∃ δ : ℝ, |δ| ≤ F.u ∧ r = x * (1 + δ) := by
  have hxne : x ≠ 0 := by
    intro h0
    have := hx.1
    rw [h0, abs_zero] at this
    exact absurd this (not_le.mpr (zpow_pos F.beta_pos _))
  have hxabs : 0 < |x| := abs_pos.mpr hxne
  refine ⟨(r - x) / x, ?_, by field_simp; ring⟩
  rw [abs_div, div_le_iff₀ hxabs]
  exact F.rn_relative_error hx hr

/-- Helper: a finite number of `F` with `|y| ≥ β^(k-1)` is an integer multiple of `β^(k-p)`. -/
lemma float_multiple {y : ℝ} (hy : F.IsFloat y) {k : ℤ} (hk : (F.β : ℝ) ^ (k - 1) ≤ |y|) :
    ∃ N : ℤ, y = (N : ℝ) * (F.β : ℝ) ^ (k - (F.p : ℤ)) := by
  obtain ⟨m, e, hm, _, _, rfl⟩ := hy
  have hb := F.one_lt_beta
  have hb0 := F.beta_pos
  have hlt : |(m : ℝ) * (F.β : ℝ) ^ (e - (F.p : ℤ))| < (F.β : ℝ) ^ e := by
    rw [abs_mul, abs_of_pos (zpow_pos hb0 _)]
    have hm' : |(m : ℝ)| < (F.β : ℝ) ^ F.p := by
      have : ((|m| : ℤ) : ℝ) < (((F.β : ℤ) ^ F.p : ℤ) : ℝ) := by exact_mod_cast hm
      push_cast at this; exact this
    have : (F.β : ℝ) ^ e = (F.β : ℝ) ^ F.p * (F.β : ℝ) ^ (e - (F.p : ℤ)) := by
      rw [← zpow_natCast, ← zpow_add₀ (ne_of_gt hb0)]; congr 1; ring
    rw [this]
    exact mul_lt_mul_of_pos_right hm' (zpow_pos hb0 _)
  have hke : k - 1 < e := by
    have := lt_of_le_of_lt hk hlt
    exact (zpow_lt_zpow_iff_right₀ hb).mp this
  refine ⟨m * (F.β : ℤ) ^ (e - k).toNat, ?_⟩
  have hek : 0 ≤ e - k := by omega
  push_cast
  rw [mul_assoc]
  congr 1
  rw [← zpow_natCast, Int.toNat_of_nonneg hek, ← zpow_add₀ (ne_of_gt hb0)]
  congr 1; ring

/-- Two distinct finite numbers of `F`, one of modulus `≥ β^k`, are at distance
`≥ β^(k-p)`. -/
lemma float_gap {w y : ℝ} (hw : F.IsFloat w) (hy : F.IsFloat y) {k : ℤ}
    (hk : (F.β : ℝ) ^ k ≤ |w|) (hne : y ≠ w) : (F.β : ℝ) ^ (k - (F.p : ℤ)) ≤ |y - w| := by
  have hb := F.one_lt_beta
  have hb0 := F.beta_pos
  have hbk1 : (F.β : ℝ) ^ (k - 1) < (F.β : ℝ) ^ k := (zpow_lt_zpow_iff_right₀ hb).mpr (by omega)
  have hkp : (F.β : ℝ) ^ (k - (F.p : ℤ)) ≤ (F.β : ℝ) ^ (k - 1) :=
    (zpow_le_zpow_iff_right₀ hb).mpr (by have := F.p_pos; omega)
  by_cases hyk : (F.β : ℝ) ^ (k - 1) ≤ |y|
  · obtain ⟨N, hN⟩ := F.float_multiple hy hyk
    obtain ⟨N', hN'⟩ := F.float_multiple hw (le_trans hbk1.le hk)
    have hsp := zpow_pos hb0 (k - (F.p : ℤ))
    have hNne : N ≠ N' := by
      intro h; apply hne; rw [hN, hN', h]
    have h1 : (1 : ℝ) ≤ |(N : ℝ) - N'| := by
      have : (1 : ℤ) ≤ |N - N'| := Int.one_le_abs (sub_ne_zero.mpr hNne)
      exact_mod_cast this
    have : y - w = ((N : ℝ) - N') * (F.β : ℝ) ^ (k - (F.p : ℤ)) := by rw [hN, hN']; ring
    rw [this, abs_mul, abs_of_pos hsp]
    nlinarith
  · push Not at hyk
    have h1 : |w| - |y| ≤ |y - w| := by
      rw [abs_sub_comm]; exact abs_sub_abs_le_abs_sub w y
    have hbk : (F.β : ℝ) ^ k - (F.β : ℝ) ^ (k - 1) ≥ (F.β : ℝ) ^ (k - 1) := by
      have : (F.β : ℝ) ^ k = (F.β : ℝ) * (F.β : ℝ) ^ (k - 1) := by
        rw [← zpow_one_add₀ (ne_of_gt hb0)]; congr 1; ring
      rw [this]
      have := zpow_pos hb0 (k - 1)
      have h2 : (2 : ℝ) ≤ F.β := by exact_mod_cast F.two_le
      nlinarith [mul_le_mul_of_nonneg_right h2 this.le]
    linarith

/-- **Stagnation in a floating-point format.** If `w` is a finite number with `|w| ≥ β^k` and
`|Δ| < β^(k-p) / 2`, then every round-to-nearest of `w + Δ` is `w` itself: the update is lost.
(The threshold is half of `β^(k-p)`, which is the spacing just *below* `β^k`; above `w` the
spacing may be up to `β` times larger.) -/
theorem stagnation {w Δ r : ℝ} (hw : F.IsFloat w) {k : ℤ} (hk : (F.β : ℝ) ^ k ≤ |w|)
    (hΔ : |Δ| < (F.β : ℝ) ^ (k - (F.p : ℤ)) / 2) (hr : F.IsRN (w + Δ) r) : r = w := by
  by_contra hne
  have hgap := F.float_gap hw hr.1 hk hne
  have h1 := hr.2 w hw
  have h2 : |(w + Δ) - w| = |Δ| := by ring_nf
  have h3 : |w - r| ≤ |(w + Δ) - r| + |Δ| := by
    have : w - r = ((w + Δ) - r) - Δ := by ring
    rw [this]; exact abs_sub _ _
  have h4 : |r - w| = |w - r| := abs_sub_comm _ _
  rw [h2] at h1
  linarith

/-- **Floating-point product.** If the partial products `P 0 = a 0`, `P (i+1) = fl(P i * a (i+1))`
(any round-to-nearest) have exact intermediate values in the normal range, and `n u < 1`, then
`|P n - ∏_{i ≤ n} a i| ≤ (n u / (1 - n u)) |∏_{i ≤ n} a i|` (Higham 2002, §3.1 and Lemma 3.1). -/
theorem fl_product_error (n : ℕ) (a P : ℕ → ℝ) (hP0 : P 0 = a 0)
    (hrn : ∀ i, i < n → F.IsRN (P i * a (i + 1)) (P (i + 1)))
    (hnorm : ∀ i, i < n → F.InNormal (P i * a (i + 1))) (hnu : (n : ℝ) * F.u < 1) :
    |P n - ∏ i ∈ Finset.range (n + 1), a i| ≤
      ((n : ℝ) * F.u / (1 - (n : ℝ) * F.u)) * |∏ i ∈ Finset.range (n + 1), a i| := by
  have hδ : ∀ i : ℕ, ∃ δ : ℝ, i < n → |δ| ≤ F.u ∧ P (i + 1) = P i * a (i + 1) * (1 + δ) := by
    intro i
    by_cases hi : i < n
    · obtain ⟨δ, hδ1, hδ2⟩ := F.rn_standard_model (hnorm i hi) (hrn i hi)
      exact ⟨δ, fun _ => ⟨hδ1, hδ2⟩⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose δ hδ using hδ
  have hform : ∀ m, m ≤ n → P m = (∏ i ∈ Finset.range (m + 1), a i) *
      ∏ i ∈ Finset.range m, (1 + δ i) := by
    intro m
    induction m with
    | zero => intro _; simp [hP0]
    | succ m ih =>
      intro hm
      have h := (hδ m (by omega)).2
      rw [h, ih (by omega), Finset.prod_range_succ a (m + 1),
        Finset.prod_range_succ (fun i => 1 + δ i) m]
      ring
  have hbound := higham_gamma_error_bound n (fun i : Fin n => δ i.val) F.u_nonneg
    (fun i => (hδ i.val i.isLt).1) hnu
  have hprod : ∏ i : Fin n, (1 + δ i.val) = ∏ i ∈ Finset.range n, (1 + δ i) :=
    Fin.prod_univ_eq_prod_range (fun i => 1 + δ i) n
  rw [hprod] at hbound
  rw [hform n le_rfl]
  set A := ∏ i ∈ Finset.range (n + 1), a i
  have : A * ∏ i ∈ Finset.range n, (1 + δ i) - A = A * ((∏ i ∈ Finset.range n, (1 + δ i)) - 1) := by
    ring
  rw [this, abs_mul]
  calc |A| * |(∏ i ∈ Finset.range n, (1 + δ i)) - 1|
      ≤ |A| * ((n : ℝ) * F.u / (1 - (n : ℝ) * F.u)) :=
        mul_le_mul_of_nonneg_left hbound (abs_nonneg _)
    _ = _ := by ring

/-- **Double rounding, relative form.** If `x` and the first rounding `x₁` lie in the normal range
of the respective formats, `x₁` is a round-to-nearest of `x` in `F'` and `x₂` one of `x₁` in `F`,
then `|x₂ - x| ≤ (u' + u + u' u) |x|`, i.e. `(1 + u')(1 + u) - 1`. -/
theorem double_rounding_relative (F' : FPFormat) {x x₁ x₂ : ℝ} (hx : F'.InNormal x)
    (hx₁ : F.InNormal x₁) (h₁ : F'.IsRN x x₁) (h₂ : F.IsRN x₁ x₂) :
    |x₂ - x| ≤ (F'.u + F.u + F'.u * F.u) * |x| := by
  obtain ⟨δ', hδ', e₁⟩ := F'.rn_standard_model hx h₁
  obtain ⟨δ, hδ, e₂⟩ := F.rn_standard_model hx₁ h₂
  have : x₂ - x = x * (δ' + δ + δ' * δ) := by rw [e₂, e₁]; ring
  rw [this, abs_mul, mul_comm]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg x)
  calc |δ' + δ + δ' * δ| ≤ |δ'| + |δ| + |δ'| * |δ| := by
        calc |δ' + δ + δ' * δ| ≤ |δ' + δ| + |δ' * δ| := abs_add_le _ _
          _ ≤ |δ'| + |δ| + |δ' * δ| := by linarith [abs_add_le δ' δ]
          _ = _ := by rw [abs_mul]
    _ ≤ F'.u + F.u + F'.u * F.u := by
        have h1 := mul_le_mul hδ' hδ (abs_nonneg _) F'.u_nonneg
        linarith

end FPFormat

end Formal.Stats.PrecisionDrift
