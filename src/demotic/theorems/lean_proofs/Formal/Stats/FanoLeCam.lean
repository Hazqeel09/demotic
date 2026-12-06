import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Le Cam Two-Point, Pinsker-KL, Fano, and Assouad Minimax Lower-Bound Barriers

Kernel-checked Lean 4.34.1 / Mathlib theorems for the exact finite-space Le Cam
two-point minimax lower bound via Total Variation, Le Cam + Pinsker KL lower
bound, symmetric Fano error floor, Assouad hypercube additive separation, and
KL-tensorization 1 / Delta^2 sample-complexity walls.
-/

namespace Formal.Stats.FanoLeCam

open scoped BigOperators

/-- Theorem 1 (Exact Finite-Space Le Cam Two-Point Minimax Lower Bound):
For probability distributions `p, q : ι → ℝ` (`p, q ≥ 0`, `∑ p = 1`, `∑ q = 1`),
separation `Δ > 0`, and complementary risk indicators `e0 x + e1 x ≥ 1`,
`max (Δ ∑ p x e0 x) (Δ ∑ q x e1 x) ≥ (Δ / 2) * (1 - TV(p, q))` where
`TV(p, q) = (1/2) ∑ |p x - q x|`. -/
theorem lecam_two_point_lb {ι : Type*} [Fintype ι]
    (p q e0 e1 : ι → ℝ) (delta : ℝ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1)
    (hdel : 0 < delta)
    (he0 : ∀ x, 0 ≤ e0 x) (he1 : ∀ x, 0 ≤ e1 x)
    (hsep : ∀ x, 1 ≤ e0 x + e1 x) :
    let tv := (1 / 2 : ℝ) * ∑ x, |p x - q x|
    (delta / 2) * (1 - tv) ≤
      max (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x) := by
  dsimp only
  have hmin_id : ∀ x : ι, min (p x) (q x) = (p x + q x - |p x - q x|) / 2 := by
    intro x
    rw [min_eq_iff]
    by_cases h : p x ≤ q x
    · left
      exact ⟨by rw [abs_of_nonpos (by linarith)]; ring, h⟩
    · right
      push Not at h
      exact ⟨by rw [abs_of_pos (by linarith)]; ring, le_of_lt h⟩
  have hsum_min : ∑ x, min (p x) (q x) = 1 - (1 / 2 : ℝ) * ∑ x, |p x - q x| := by
    simp_rw [hmin_id]
    have hsplit : ∑ x, (p x + q x - |p x - q x|) / 2 =
        (1 / 2 : ℝ) * (∑ x, p x + ∑ x, q x - ∑ x, |p x - q x|) := by
      simp_rw [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      ring
    rw [hsplit, hp1, hq1]
    ring
  have hpair : ∑ x, min (p x) (q x) ≤ (∑ x, p x * e0 x) + (∑ x, q x * e1 x) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro x _
    have h1 : min (p x) (q x) * e0 x ≤ p x * e0 x :=
      mul_le_mul_of_nonneg_right (min_le_left _ _) (he0 x)
    have h2 : min (p x) (q x) * e1 x ≤ q x * e1 x :=
      mul_le_mul_of_nonneg_right (min_le_right _ _) (he1 x)
    have h3 : min (p x) (q x) ≤ min (p x) (q x) * (e0 x + e1 x) := by
      have hm : 0 ≤ min (p x) (q x) := le_min (hp x) (hq x)
      nlinarith [hsep x]
    linarith
  have havg : (delta / 2) * (∑ x, min (p x) (q x)) ≤
      max (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x) := by
    have h1 := le_max_left (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x)
    have h2 := le_max_right (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x)
    nlinarith
  rw [hsum_min] at havg
  exact havg

/-- Theorem 2 (Le Cam + Pinsker KL Minimax Lower Bound):
Whenever total variation obeys Pinsker's bound `tv ≤ √(kl / 2)` (`kl ≥ 0`) and
`Δ > 0`, Le Cam's floor `(Δ / 2) * (1 - tv)` is bounded below by
`(Δ / 2) * (1 - √(kl / 2))`, which is strictly positive whenever `kl < 2`. -/
theorem lecam_pinsker_kl (delta tv kl : ℝ)
    (hdel : 0 < delta) (hkl : 0 ≤ kl) (hpins : tv ≤ Real.sqrt (kl / 2)) :
    ((delta / 2) * (1 - Real.sqrt (kl / 2)) ≤ (delta / 2) * (1 - tv)) ∧
    (kl < 2 → 0 < (delta / 2) * (1 - Real.sqrt (kl / 2))) := by
  refine ⟨by nlinarith, ?_⟩
  intro hlt2
  have hrt : Real.sqrt (kl / 2) < 1 := by
    calc Real.sqrt (kl / 2) < Real.sqrt 1 := Real.sqrt_lt_sqrt (by linarith) (by linarith)
      _ = 1 := Real.sqrt_one
  nlinarith

/-- Theorem 3 (Symmetric Fano Hypothesis-Testing Error Lower Floor):
For `M ≥ 2` hypotheses (`ln M > 0`), mutual information `I`, and error
probability `Pe` obeying Fano's inequality `ln M - I ≤ ln 2 + Pe * ln M`,
the error probability satisfies `1 - (I + ln 2) / ln M ≤ Pe`. -/
theorem fano_sym_error_lb (M : ℕ) (I Pe : ℝ)
    (hM : 2 ≤ M)
    (hfano : Real.log (M : ℝ) - I ≤ Real.log 2 + Pe * Real.log (M : ℝ)) :
    1 - (I + Real.log 2) / Real.log (M : ℝ) ≤ Pe := by
  have hM1 : (1 : ℝ) < (M : ℝ) := by
    have : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
    linarith
  have hlogM : 0 < Real.log (M : ℝ) := Real.log_pos hM1
  have hrearr : Real.log (M : ℝ) - (I + Real.log 2) ≤ Pe * Real.log (M : ℝ) := by linarith
  have hdiv : (Real.log (M : ℝ) - (I + Real.log 2)) / Real.log (M : ℝ) ≤ Pe :=
    (div_le_iff₀ hlogM).mpr hrearr
  have hsimp : (Real.log (M : ℝ) - (I + Real.log 2)) / Real.log (M : ℝ) =
      1 - (I + Real.log 2) / Real.log (M : ℝ) := by
    rw [sub_div, div_self (ne_of_gt hlogM)]
  linarith

/-- Theorem 4 (Assouad Hypercube Additive Coordinate Separation):
If each of `d` binary hypercube coordinates incurs minimax error `r j ≥ c`,
total additive Hamming risk obeys `d * c ≤ ∑ j : Fin d, r j`. -/
theorem assouad_hypercube_lb (d : ℕ) (r : Fin d → ℝ) (c : ℝ)
    (hcoord : ∀ j, c ≤ r j) :
    (d : ℝ) * c ≤ ∑ j : Fin d, r j := by
  have hsum : ∑ _j : Fin d, c ≤ ∑ j : Fin d, r j := Finset.sum_le_sum (fun j _ => hcoord j)
  simpa using hsum

/-- Theorem 5 (KL Tensorization 1 / Delta^2 Sample-Complexity Wall):
If single-sample KL obeys `kl1 ≤ κ * Δ^2` (`κ, Δ > 0`), then achieving
`n`-sample distinguishability `c0 ≤ n * kl1` (`c0 > 0, n > 0`) forces
`c0 / (κ * Δ^2) ≤ n`. -/
theorem kl_tensor_sample_wall (kappa delta kl1 c0 n : ℝ)
    (hkap : 0 < kappa) (hdel : 0 < delta) (hn : 0 < n)
    (hkl1 : kl1 ≤ kappa * delta ^ 2) (hdist : c0 ≤ n * kl1) :
    c0 / (kappa * delta ^ 2) ≤ n := by
  have hden : 0 < kappa * delta ^ 2 := mul_pos hkap (sq_pos_of_pos hdel)
  rw [div_le_iff₀ hden]
  nlinarith

end Formal.Stats.FanoLeCam
