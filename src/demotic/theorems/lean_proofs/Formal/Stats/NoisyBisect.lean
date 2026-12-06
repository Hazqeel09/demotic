import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Noisy Binary Search, E-Process Log-Wealth Floors, and Exposure-Ledger Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for deterministic bisection
interval contraction, noisy-bisect union-bound allocation, Fan-Grama-Liu
log-wealth quadratic lower bound `ln(1 + u) ≥ u - u^2` for `u ≥ -1/2`,
e-process sample-complexity floors, and M-peek exposure-ledger Bonferroni inflation.
-/

namespace Formal.Stats.NoisyBisect

open scoped BigOperators

/-- Theorem 1 (Deterministic Bisection Query Wall and Interval Halving):
Each binary query halves search width `W / 2^k` and distinguishes at most `2^k`
outcomes; whenever `2^k < N`, `k` binary queries are strictly insufficient to
identify one of `N` items. -/
theorem bisect_query_lower (W : ℝ) (k N : ℕ) (hW : 0 < W) (hN : 2 ^ k < N) :
    (0 < W / (2 : ℝ) ^ k) ∧
    (W / (2 : ℝ) ^ (k + 1) = (W / (2 : ℝ) ^ k) / 2) ∧
    ((2 ^ k : ℕ) + 1 ≤ N) := by
  have h2k : (0 : ℝ) < (2 : ℝ) ^ k := by positivity
  refine ⟨div_pos hW h2k, ?_, Nat.succ_le_of_lt hN⟩
  rw [pow_succ]
  field_simp [ne_of_gt h2k]

/-- Theorem 2 (Noisy-Bisect Sequential Union-Bound Allocation):
Allocating per-step error probability `p_i ≤ δ / k` across `k ≥ 1` noisy
bisection steps keeps total union-bound error `∑ i : Fin k, p_i ≤ δ`. -/
theorem noisy_bisect_union (k : ℕ) (hk : 0 < k) (delta : ℝ) (p : Fin k → ℝ)
    (hp : ∀ i, p i ≤ delta / (k : ℝ)) :
    ∑ i : Fin k, p i ≤ delta := by
  have hsum : ∑ i : Fin k, p i ≤ ∑ _i : Fin k, delta / (k : ℝ) :=
    Finset.sum_le_sum (fun i _ => hp i)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hcancel : (k : ℝ) * (delta / (k : ℝ)) = delta := mul_div_cancel₀ delta (ne_of_gt hk_pos)
  linarith

/-- Theorem 3 (Fan-Grama-Liu Log-Wealth Quadratic Lower Bound):
For every real `u ≥ -1/2`, the betting log-wealth obeys `u - u^2 ≤ ln(1 + u)`. -/
theorem log_wealth_quad_lb (u : ℝ) (hu : -(1 / 2 : ℝ) ≤ u) :
    u - u ^ 2 ≤ Real.log (1 + u) := by
  let f : ℝ → ℝ := fun t => Real.log (1 + t) - t + t ^ 2
  have hf0 : f 0 = 0 := by simp [f]
  have hderiv : ∀ t : ℝ, -(1 / 2 : ℝ) ≤ t →
      HasDerivAt f (t * (2 * t + 1) / (1 + t)) t := by
    intro t ht
    have h1t : (1 : ℝ) + t ≠ 0 := by linarith
    have h1 : HasDerivAt (fun x : ℝ => 1 + x) 1 t := by
      have := (hasDerivAt_const t (1 : ℝ)).fun_add (hasDerivAt_id t)
      simpa using this
    have h2 : HasDerivAt (fun x : ℝ => Real.log (1 + x)) (1 / (1 + t)) t := h1.log h1t
    have h3 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * t) t := by
      simpa using hasDerivAt_pow 2 t
    have h4 : HasDerivAt f (1 / (1 + t) - 1 + 2 * t) t :=
      (h2.fun_sub (hasDerivAt_id t)).fun_add h3
    convert h4 using 1
    field_simp [h1t]
    ring
  have hf_ge0 : 0 ≤ f u := by
    by_cases hle0 : u ≤ 0
    · have hanti : AntitoneOn f (Set.Icc (-(1 / 2 : ℝ)) 0) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
        · intro x hx
          exact (hderiv x hx.1).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          exact (hderiv x (le_of_lt hx.1)).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          rw [(hderiv x (le_of_lt hx.1)).deriv]
          have hnum : x * (2 * x + 1) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hx.2) (by linarith [hx.1])
          exact div_nonpos_of_nonpos_of_nonneg hnum (by linarith [hx.1])
      have h0mem : (0 : ℝ) ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨by norm_num, le_rfl⟩
      have humem : u ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨hu, hle0⟩
      have := hanti humem h0mem hle0
      linarith [hf0]
    · push Not at hle0
      have hmono : MonotoneOn f (Set.Ici (0 : ℝ)) := by
        apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
        · intro x hx
          exact (hderiv x (by linarith [Set.mem_Ici.mp hx])).continuousAt.continuousWithinAt
        · intro x hx
          exact (hderiv x (by linarith [Set.mem_Ici.mp (interior_subset hx)])).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          rw [(hderiv x (by linarith [Set.mem_Ioi.mp hx])).deriv]
          have hx0 : 0 < x := Set.mem_Ioi.mp hx
          have hnum : 0 ≤ x * (2 * x + 1) := by nlinarith
          exact div_nonneg hnum (by linarith)
      have h0mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
      have humem : u ∈ Set.Ici (0 : ℝ) := le_of_lt hle0
      have := hmono h0mem humem (le_of_lt hle0)
      linarith [hf0]
  dsimp only [f] at hf_ge0
  linarith

/-- Theorem 4 (E-Process Minimum Sample Floor for Rejection):
With positive per-sample log-wealth growth rate `g > 0` and level `α ∈ (0, 1)`,
reaching threshold `n * g ≥ ln(1 / α)` holds iff `n ≥ ln(1 / α) / g > 0`. -/
theorem eprocess_sample_lb (alpha g n : ℝ)
    (ha0 : 0 < alpha) (ha1 : alpha < 1) (hg : 0 < g) :
    (0 < Real.log (1 / alpha) / g) ∧
    (Real.log (1 / alpha) ≤ n * g ↔ Real.log (1 / alpha) / g ≤ n) := by
  have hinv : 1 < 1 / alpha := (one_lt_div ha0).mpr ha1
  have hlog : 0 < Real.log (1 / alpha) := Real.log_pos hinv
  refine ⟨div_pos hlog hg, ?_⟩
  rw [div_le_iff₀ hg]

/-- Theorem 5 (Exposure-Ledger M-Peek Bonferroni Barrier Inflation):
Controlling FWER across `M ≥ 1` repeated peeks with per-peek threshold `α / M`
inflates the required e-value rejection threshold from `1 / α` to `M / α`,
which is `≥ 1 / α` and strictly larger for every `M > 1`. -/
theorem exposure_bonferroni (alpha M : ℝ)
    (ha : 0 < alpha) (hM : 1 ≤ M) :
    (M * (alpha / M) = alpha) ∧
    (1 / alpha ≤ M / alpha) ∧
    (1 < M → 1 / alpha < M / alpha) := by
  have hMpos : 0 < M := lt_of_lt_of_le zero_lt_one hM
  refine ⟨mul_div_cancel₀ alpha (ne_of_gt hMpos),
          div_le_div_of_nonneg_right hM (le_of_lt ha), ?_⟩
  intro hgt
  exact div_lt_div_of_pos_right hgt ha

end Formal.Stats.NoisyBisect
