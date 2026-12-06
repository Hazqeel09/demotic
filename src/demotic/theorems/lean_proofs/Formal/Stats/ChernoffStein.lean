import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Neyman-Pearson Optimality, Chernoff-Bhattacharyya Ceilings, and Attribution Length

Kernel-checked Lean 4.34.1 / Mathlib theorems for exact finite-space Neyman-Pearson
likelihood-ratio optimality, Chernoff/Bhattacharyya exponent error ceilings,
product-sequence exponential decay, minimum document-length floors, and
multi-class union-bound Chernoff attenuation.
-/

namespace Formal.Stats.ChernoffStein

open scoped BigOperators

/-- Theorem 1 (Exact Finite-Space Neyman-Pearson Likelihood-Ratio Optimality):
For nonnegative densities `p, q : ι → ℝ`, threshold `τ > 0`, and test `φ*` taking
values in `[0, 1]` that accepts whenever `p x > τ q x` and rejects whenever
`p x < τ q x`, every `[0, 1]`-valued test `φ` with no larger false-positive rate
`∑ q x * φ x ≤ ∑ q x * φ* x` obeys `∑ p x * φ x ≤ ∑ p x * φ* x`. -/
theorem neyman_pearson_opt {ι : Type*} [Fintype ι]
    (p q phiStar phi : ι → ℝ) (tau : ℝ)
    (htau : 0 < tau)
    (hphi0 : ∀ x, 0 ≤ phi x) (hphi1 : ∀ x, phi x ≤ 1)
    (hgt : ∀ x, tau * q x < p x → phiStar x = 1)
    (hlt : ∀ x, p x < tau * q x → phiStar x = 0)
    (hlevel : ∑ x, q x * phi x ≤ ∑ x, q x * phiStar x) :
    ∑ x, p x * phi x ≤ ∑ x, p x * phiStar x := by
  have hpt : ∀ x : ι, 0 ≤ (phiStar x - phi x) * (p x - tau * q x) := by
    intro x
    rcases lt_trichotomy (p x) (tau * q x) with h1 | h2 | h3
    · rw [hlt x h1]
      exact mul_nonneg_of_nonpos_of_nonpos (by linarith [hphi0 x]) (by linarith)
    · rw [h2, sub_self, mul_zero]
    · rw [hgt x h3]
      exact mul_nonneg (by linarith [hphi1 x]) (by linarith)
  have hsum : 0 ≤ ∑ x, (phiStar x - phi x) * (p x - tau * q x) :=
    Finset.sum_nonneg (fun x _ => hpt x)
  have hexp : ∑ x, (phiStar x - phi x) * (p x - tau * q x) =
      (∑ x, p x * phiStar x - ∑ x, p x * phi x) -
      tau * (∑ x, q x * phiStar x - ∑ x, q x * phi x) := by
    have hterm : ∀ x : ι, (phiStar x - phi x) * (p x - tau * q x) =
        (p x * phiStar x - p x * phi x) - tau * (q x * phiStar x - q x * phi x) := by
      intro x; ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib]
  rw [hexp] at hsum
  nlinarith

/-- Theorem 2 (Exact Chernoff-Bhattacharyya Overlap Ceiling):
For nonnegative distributions `p, q : ι → ℝ` and any exponent `t ∈ (0, 1)`,
`∑ x, min (p x) (q x) ≤ ∑ x, (p x)^t * (q x)^(1 - t)`. -/
theorem chernoff_t_ceiling {ι : Type*} [Fintype ι]
    (p q : ι → ℝ) (t : ℝ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (ht0 : 0 < t) (ht1 : t < 1) :
    ∑ x, min (p x) (q x) ≤ ∑ x, (p x) ^ t * (q x) ^ (1 - t) := by
  apply Finset.sum_le_sum
  intro x _
  set m := min (p x) (q x)
  have hm0 : 0 ≤ m := le_min (hp x) (hq x)
  by_cases hm_zero : m = 0
  · rw [hm_zero]
    exact mul_nonneg (Real.rpow_nonneg (hp x) t) (Real.rpow_nonneg (hq x) (1 - t))
  · have hm_pos : 0 < m := lt_of_le_of_ne hm0 (Ne.symm hm_zero)
    have h1 : m ^ t ≤ (p x) ^ t :=
      Real.rpow_le_rpow hm0 (min_le_left _ _) (le_of_lt ht0)
    have h2 : m ^ (1 - t) ≤ (q x) ^ (1 - t) :=
      Real.rpow_le_rpow hm0 (min_le_right _ _) (by linarith)
    have hmul : m ^ t * m ^ (1 - t) ≤ (p x) ^ t * (q x) ^ (1 - t) :=
      mul_le_mul h1 h2 (Real.rpow_nonneg hm0 _) (Real.rpow_nonneg (hp x) _)
    have hpow : m ^ t * m ^ (1 - t) = m := by
      rw [← Real.rpow_add hm_pos]
      have : t + (1 - t) = 1 := by ring
      rw [this, Real.rpow_one]
    linarith

/-- Theorem 3 (Product-Sequence Exponential Chernoff Decay):
For per-token Bhattacharyya overlap `B ∈ (0, 1)` with exponent `C = -ln B > 0`,
`L`-token overlap obeys `B^L = exp(-L * C)` and strictly decreases with `L`. -/
theorem product_exp_decay (B : ℝ) (L : ℕ) (hB0 : 0 < B) (hB1 : B < 1) :
    let C := -Real.log B
    (0 < C) ∧
    (B ^ L = Real.exp (-(L : ℝ) * C)) ∧
    (B ^ (L + 1) < B ^ L) := by
  dsimp only
  have hlog_neg : Real.log B < 0 := Real.log_neg hB0 hB1
  have hC : 0 < -Real.log B := by linarith
  have hexp : B ^ L = Real.exp (-(L : ℝ) * (-Real.log B)) := by
    have harg : -(L : ℝ) * (-Real.log B) = (L : ℝ) * Real.log B := by ring
    rw [harg, Real.exp_nat_mul, Real.exp_log hB0]
  have hdec : B ^ (L + 1) < B ^ L := by
    rw [pow_succ]
    have hBp : 0 < B ^ L := pow_pos hB0 L
    nlinarith
  exact ⟨hC, hexp, hdec⟩

/-- Theorem 4 (Minimum Document-Length Attribution Floor):
For positive Chernoff exponent `C > 0` and error budget `ε ∈ (0, 1)`,
exponential error obeys `exp(-L * C) ≤ ε` iff `L ≥ ln(1 / ε) / C > 0`. -/
theorem min_doc_len_floor (C eps L : ℝ)
    (hC : 0 < C) (he0 : 0 < eps) (he1 : eps < 1) :
    (0 < Real.log (1 / eps) / C) ∧
    (Real.exp (-L * C) ≤ eps ↔ Real.log (1 / eps) / C ≤ L) := by
  have hlog_pos : 0 < Real.log (1 / eps) := Real.log_pos ((one_lt_div he0).mpr he1)
  have hiff : Real.exp (-L * C) ≤ eps ↔ Real.log (1 / eps) / C ≤ L := by
    have hlog_inv : Real.log (1 / eps) = -Real.log eps := by
      rw [one_div, Real.log_inv]
    rw [hlog_inv, div_le_iff₀ hC]
    constructor
    · intro h
      have h1 := Real.log_le_log (Real.exp_pos _) h
      rw [Real.log_exp] at h1
      linarith
    · intro h
      have h1 : -L * C ≤ Real.log eps := by linarith
      have h2 := Real.exp_le_exp.mpr h1
      rwa [Real.exp_log he0] at h2
  exact ⟨div_pos hlog_pos hC, hiff⟩

/-- Theorem 5 (Multi-Class Union-Bound Minimum-Chernoff Exponent):
Across `M` rival classes with pairwise exponents `C j ≥ Cmin` and document
length `L ≥ 0`, union-bound misattribution obeys
`∑ j : Fin M, exp(-L * C j) ≤ M * exp(-L * Cmin)`. -/
theorem multiclass_union_exp (M : ℕ) (C : Fin M → ℝ) (Cmin L : ℝ)
    (hL : 0 ≤ L) (hmin : ∀ j, Cmin ≤ C j) :
    ∑ j : Fin M, Real.exp (-L * C j) ≤ (M : ℝ) * Real.exp (-L * Cmin) := by
  have hsum : ∑ j : Fin M, Real.exp (-L * C j) ≤ ∑ _j : Fin M, Real.exp (-L * Cmin) := by
    apply Finset.sum_le_sum
    intro j _
    exact Real.exp_le_exp.mpr (by nlinarith [hmin j])
  simpa using hsum

end Formal.Stats.ChernoffStein
