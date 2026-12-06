import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Floor.Defs
import Mathlib.Algebra.Order.Round
import Mathlib.Tactic

/-!
# Floating-Point Precision, Hybrid Trunk-Denoiser Drift, and Sub-ULP Barriers

Five exact non-asymptotic theorems for finite-precision arithmetic and iterative schemes:
1. `higham_gamma_error_bound`: Higham's multiplicative rounding error bound
   `|∏ (1 + δ_k) - 1| ≤ K u / (1 - K u)` whenever `|δ_k| ≤ u` and `K u < 1`.
2. `hybrid_trunk_diffusion_drift`: Exact error propagation through a two-stage pipeline
   (stage-1 trunk error `ε₁` followed by `S` iterative steps with Lipschitz constants `L_s`
   and per-step rounding errors `u₂ M_s`).
3. `sub_ulp_stagnation_wall`: Any perturbation `|Δ| < u / 2` leaves `w + Δ` strictly closer
   to `w` than to every other grid point `w + k u` (`k : ℤ, k ≠ 0`).
4. `contractive_fixed_point_err`: For a `ρ`-contractive iteration (`0 ≤ ρ < 1`) with per-step
   error `≤ η`, `e_K ≤ ρ^K e_0 + ((1 - ρ^K)/(1 - ρ)) η ≤ ρ^K e_0 + η / (1 - ρ)`.
5. `double_vs_single_rounding`: Single-grid rounding error `≤ Δ/2`, two-stage rounding error
   `≤ (Δ + δ)/2`, and an exact constructive witness attaining `(Δ + δ)/2 > Δ/2`.
-/

namespace Formal.Stats.PrecisionDrift

open scoped BigOperators

/-- **Theorem 1 (Higham Multiplicative Rounding Error Bound, Lemma 3.1).**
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

/-- **Theorem 2 (Hybrid Trunk + Iterative-Denoiser Precision Drift Decomposition).**
In a two-stage pipeline with initial trunk error `e 0 ≤ ε₁` followed by `S` iterative steps
satisfying `e (s + 1) ≤ L s * e s + u₂ * M s` (`0 ≤ L s`, `0 ≤ u₂`, `0 ≤ M s`), the final error
obeys the exact amplification decomposition
`e S ≤ ε₁ * (∏ j < S, L j) + u₂ * ∑ s < S, M s * (∏ j ∈ [s + 1, S), L j)`. -/
theorem hybrid_trunk_diffusion_drift (S : ℕ) (e L M : ℕ → ℝ) {ε₁ u₂ : ℝ}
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

/-- **Theorem 3 (Sub-ULP Update Stagnation Wall).**
If a uniform floating-point grid has spacing `u > 0` around a representable value `w` and an
update satisfies `|Δ| < u / 2`, then `w + Δ` is strictly closer to `w` than to EVERY other grid
point `w + k * u` (`k : ℤ, k ≠ 0`). Consequently, round-to-nearest absorbs `Δ` to zero. -/
theorem sub_ulp_stagnation_wall (w u Δ : ℝ) (hu : 0 < u) (hΔ : |Δ| < u / 2) :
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

/-- **Theorem 4 (Contractive Fixed-Point Iterative Noise Ceiling).**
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

/-- **Theorem 5 (Double Rounding vs. Single Rounding Sharp Degradation).**
(a) Single rounding to spacing `Δ > 0` always achieves error `≤ Δ / 2`.
(b) Two-stage rounding (first with error `≤ δ / 2`, then with error `≤ Δ / 2`) satisfies
    total error `≤ (Δ + δ) / 2`.
(c) Whenever `0 < δ`, there exist `x, x₁, x₂` with `|x₁ - x| ≤ δ / 2` and `|x₂ - x₁| ≤ Δ / 2`
    that strictly exceed the single-rounding half-ULP bound and attain `|x₂ - x| = (Δ + δ) / 2`. -/
theorem double_vs_single_rounding {Δ δ : ℝ} (hΔ : 0 < Δ) (hδ : 0 < δ) :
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

end Formal.Stats.PrecisionDrift
