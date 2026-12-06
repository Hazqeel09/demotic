import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import Formal.Stats.Divergence

/-!
# Neyman-Pearson optimality, a Chernoff bound for i.i.d. tests, and a finite-n Stein converse

Kernel-checked Lean 4 / Mathlib statements on finite sample spaces:

* the Neyman-Pearson lemma (finite space, randomized tests);
* the pointwise bound `min(p, q) ≤ p^t q^(1-t)` and, for `L` i.i.d. observations, the Chernoff
  bound `Σ min(p^L, q^L) ≤ (Σ p^t q^(1-t))^L` on the total (equal-weight) error of any test;
* a finite-`n` converse for Stein's lemma, from the data-processing inequality and KL
  tensorization of `Divergence.lean`: any test that accepts `p^n` with probability `a`
  and `q^n` with probability `b ∈ (0, 1)` satisfies `a · log(1/b) ≤ n · KL(p ‖ q) + log 2`;
* scalar lemmas (`B^L = exp(-L C)`, the length threshold, a union bound) used to read off the
  length needed for the Chernoff bound to be at most a target error.

The asymptotic Chernoff-Stein theorem (the optimal type-II error exponent equals `KL(p ‖ q)`)
is NOT formalized here: only the converse inequality at finite `n` is.
-/

namespace Formal.Stats.ChernoffStein

open scoped BigOperators
open Solved.Stats

/-- Theorem 1 (Finite-Space Neyman-Pearson Likelihood-Ratio Optimality):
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

/-- Theorem 2 (Chernoff-Bhattacharyya Overlap Ceiling):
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


/-- Chernoff bound for `L` i.i.d. observations (Chernoff 1952; Cover and Thomas, Section 11.9):
for nonnegative `p, q` and `t ∈ (0, 1)`,
`Σ_{xs : Fin L → α} min(Π p(xs i), Π q(xs i)) ≤ (Σ_x p(x)^t q(x)^(1-t))^L`.
With `p, q` probability vectors the left side is the total error of the likelihood-ratio test
with equal weights on the two hypotheses. -/
theorem chernoff_iid_bound {α : Type*} [Fintype α] (L : ℕ) (p q : α → ℝ) (t : ℝ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (ht0 : 0 < t) (ht1 : t < 1) :
    ∑ xs : Fin L → α, min (iidLaw L p xs) (iidLaw L q xs) ≤
      (∑ x, (p x) ^ t * (q x) ^ (1 - t)) ^ L := by
  have h1 := chernoff_t_ceiling (iidLaw L p) (iidLaw L q) t
    (iidLaw_nonneg L hp) (iidLaw_nonneg L hq) ht0 ht1
  refine h1.trans (le_of_eq ?_)
  have hterm : ∀ xs : Fin L → α,
      (iidLaw L p xs) ^ t * (iidLaw L q xs) ^ (1 - t) =
        ∏ i, ((p (xs i)) ^ t * (q (xs i)) ^ (1 - t)) := by
    intro xs
    unfold iidLaw
    rw [← Real.finsetProd_rpow Finset.univ (fun i => p (xs i)) (fun i _ => hp _) t,
      ← Real.finsetProd_rpow Finset.univ (fun i => q (xs i)) (fun i _ => hq _) (1 - t),
      Finset.prod_mul_distrib]
  simp_rw [hterm]
  rw [← Fintype.prod_sum (fun (_ : Fin L) (x : α) => (p x) ^ t * (q x) ^ (1 - t))]
  simp

/-- Scalar lemma: for `B ∈ (0, 1)` and `C = -log B > 0`, `B^L = exp(-L C)` and `B^L` strictly
decreases in `L`. -/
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

/-- Scalar lemma: for `C > 0` and `ε ∈ (0, 1)`, `exp(-L C) ≤ ε` iff `L ≥ log(1/ε)/C`
(and this threshold is positive). -/
theorem exp_decay_length_threshold (C eps L : ℝ)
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

/-- Chernoff bound read as a sample-size statement: if `B = Σ_x p(x)^t q(x)^(1-t) ∈ (0, 1)` and
`L ≥ log(1/ε)/(-log B)`, then the total error `Σ min(p^L, q^L)` is at most `ε`. -/
theorem chernoff_error_le_of_length {α : Type*} [Fintype α] (L : ℕ) (p q : α → ℝ) (t eps : ℝ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (ht0 : 0 < t) (ht1 : t < 1)
    (hB0 : 0 < ∑ x, (p x) ^ t * (q x) ^ (1 - t))
    (hB1 : ∑ x, (p x) ^ t * (q x) ^ (1 - t) < 1)
    (he0 : 0 < eps) (he1 : eps < 1)
    (hL : Real.log (1 / eps) / (-Real.log (∑ x, (p x) ^ t * (q x) ^ (1 - t))) ≤ (L : ℝ)) :
    ∑ xs : Fin L → α, min (iidLaw L p xs) (iidLaw L q xs) ≤ eps := by
  have hb := chernoff_iid_bound L p q t hp hq ht0 ht1
  obtain ⟨hC, hexp, -⟩ := product_exp_decay (∑ x, (p x) ^ t * (q x) ^ (1 - t)) L hB0 hB1
  have hfloor := (exp_decay_length_threshold (-Real.log (∑ x, (p x) ^ t * (q x) ^ (1 - t))) eps L hC he0
    he1).2.mpr hL
  rw [hexp] at hb
  exact hb.trans hfloor

/-- Scalar union bound: if `C j ≥ Cmin` for all `j : Fin M` and `L ≥ 0` then
`Σ_j exp(-L C j) ≤ M exp(-L Cmin)`. -/
theorem multiclass_union_exp (M : ℕ) (C : Fin M → ℝ) (Cmin L : ℝ)
    (hL : 0 ≤ L) (hmin : ∀ j, Cmin ≤ C j) :
    ∑ j : Fin M, Real.exp (-L * C j) ≤ (M : ℝ) * Real.exp (-L * Cmin) := by
  have hsum : ∑ j : Fin M, Real.exp (-L * C j) ≤ ∑ _j : Fin M, Real.exp (-L * Cmin) := by
    apply Finset.sum_le_sum
    intro j _
    exact Real.exp_le_exp.mpr (by nlinarith [hmin j])
  simpa using hsum

/-! ### Finite-`n` Stein converse -/

/-- `a log a - a log b = a log (a / b)` for `a ≥ 0`, `b > 0` (the `a = 0` case holds since
`0 · log _ = 0`). -/
lemma mul_log_div_eq {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) :
    a * Real.log (a / b) = a * Real.log a - a * Real.log b := by
  rcases ha.eq_or_lt with h | h
  · rw [← h]; simp
  · rw [Real.log_div (ne_of_gt h) (ne_of_gt hb)]; ring

/-- Binary entropy bound `a log a + (1-a) log (1-a) ≥ -log 2` for `a ∈ [0, 1]`
(from Gibbs' inequality against the uniform Bernoulli). -/
lemma neg_log_two_le_negEntropy {a : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    -Real.log 2 ≤ a * Real.log a + (1 - a) * Real.log (1 - a) := by
  have hg := finKL_nonneg (p := bernPMF a) (q := bernPMF (1 / 2))
    (bernPMF_nonneg ha0 ha1) (bernPMF_nonneg (by norm_num) (by norm_num))
    (bernPMF_sum a) (bernPMF_sum _) (fun b _ => bernPMF_pos (by norm_num) (by norm_num) b)
  rw [finKL_bern] at hg
  unfold binKL at hg
  rw [mul_log_div_eq ha0 (by norm_num), mul_log_div_eq (by linarith) (by norm_num)] at hg
  have hl : Real.log (1 / 2) = -Real.log 2 := by rw [one_div, Real.log_inv]
  have h12 : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
  rw [h12, hl] at hg
  nlinarith

/-- Lower bound on binary relative entropy: `a log(1/b) - log 2 ≤ kl(a ‖ b)`
for `a ∈ [0, 1]`, `b ∈ (0, 1)`. -/
lemma binKL_ge_mul_log_inv {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 < b) (hb1 : b < 1) :
    a * Real.log (1 / b) - Real.log 2 ≤ binKL a b := by
  unfold binKL
  rw [mul_log_div_eq ha0 hb0, mul_log_div_eq (by linarith) (by linarith)]
  have hent := neg_log_two_le_negEntropy ha0 ha1
  have hl1b : Real.log (1 - b) ≤ 0 := Real.log_nonpos (by linarith) (by linarith)
  have hinv : Real.log (1 / b) = -Real.log b := by rw [one_div, Real.log_inv]
  rw [hinv]
  nlinarith [mul_nonneg (by linarith : 0 ≤ 1 - a) (by linarith : 0 ≤ -Real.log (1 - b))]

/-- **Finite-`n` converse of Stein's lemma** (the lemma is attributed to C. Stein and first published by Chernoff 1956; cf. Cover and Thomas, Elements of Information Theory, Section 11.8, which proves the converse via typical sets; the data-processing argument below and this
finite-`n` form with the explicit `log 2` slack is derived here from `Divergence.lean`). Let `p, q` be probability vectors on a finite
set with `q > 0`, and `φ : (Fin n → α) → [0, 1]` a randomized test that accepts `p^n` with
probability `a = Σ φ p^n` and `q^n` with probability `b = Σ φ q^n ∈ (0, 1)`. Then
`a · log(1/b) ≤ n · KL(p ‖ q) + log 2`.
Proof: data processing (`binKL_le_finKL`) gives `kl(a ‖ b) ≤ KL(p^n ‖ q^n)`, tensorization
(`finKL_iid`) gives `KL(p^n ‖ q^n) = n KL(p ‖ q)`, and `binKL_ge_mul_log_inv` bounds
`kl(a ‖ b)` below. -/
theorem stein_converse_finite {α : Type*} [Fintype α] (n : ℕ) {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp : ∑ x, p x = 1) (hq0 : ∀ x, 0 < q x) (hq : ∑ x, q x = 1)
    (φ : (Fin n → α) → ℝ) (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (hb0 : 0 < ∑ x, φ x * iidLaw n q x) (hb1 : ∑ x, φ x * iidLaw n q x < 1) :
    (∑ x, φ x * iidLaw n p x) * Real.log (1 / ∑ x, φ x * iidLaw n q x) ≤
      (n : ℝ) * finKL p q + Real.log 2 := by
  have hP0 := iidLaw_nonneg n hp0
  have hQ0 : ∀ x, 0 ≤ iidLaw n q x := fun x => (iidLaw_pos n hq0 x).le
  have hPs := iidLaw_sum_eq_one n hp
  have hQs := iidLaw_sum_eq_one n hq
  have habs : ∀ x, iidLaw n p x ≠ 0 → 0 < iidLaw n q x := fun x _ => iidLaw_pos n hq0 x
  have hdpi := binKL_le_finKL hP0 hQ0 hPs hQs habs hφ0 hφ1 hb0 hb1
  have hten := finKL_iid n hp0 hp (fun x _ => hq0 x)
  have ha0 : 0 ≤ ∑ x, φ x * iidLaw n p x :=
    Finset.sum_nonneg fun x _ => mul_nonneg (hφ0 x) (hP0 x)
  have ha1 : ∑ x, φ x * iidLaw n p x ≤ 1 := by
    rw [← hPs]
    exact Finset.sum_le_sum fun x _ => by
      nlinarith [hφ1 x, hP0 x, mul_le_mul_of_nonneg_right (hφ1 x) (hP0 x)]
  have hlow := binKL_ge_mul_log_inv ha0 ha1 hb0 hb1
  rw [hten] at hdpi
  linarith

/-- Stein converse in exponent form: if the test accepts `p^n` with probability at least
`1 - ε` (type-I error at most `ε < 1` under `p^n`), then its acceptance probability `b` under
`q^n` (the type-II error), when in `(0, 1)`, satisfies
`b ≥ exp(-(n KL(p ‖ q) + log 2)/(1 - ε))`. -/
theorem stein_type_two_lower_bound {α : Type*} [Fintype α] (n : ℕ) {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp : ∑ x, p x = 1) (hq0 : ∀ x, 0 < q x) (hq : ∑ x, q x = 1)
    (φ : (Fin n → α) → ℝ) (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (hb0 : 0 < ∑ x, φ x * iidLaw n q x) (hb1 : ∑ x, φ x * iidLaw n q x < 1)
    (eps : ℝ) (heps : eps < 1) (hacc : 1 - eps ≤ ∑ x, φ x * iidLaw n p x) :
    Real.exp (-((n : ℝ) * finKL p q + Real.log 2) / (1 - eps)) ≤ ∑ x, φ x * iidLaw n q x := by
  set b := ∑ x, φ x * iidLaw n q x with hb
  have h := stein_converse_finite n hp0 hp hq0 hq φ hφ0 hφ1 hb0 hb1
  have hlogpos : 0 < Real.log (1 / b) := Real.log_pos ((one_lt_div hb0).mpr hb1)
  have h1 : (1 - eps) * Real.log (1 / b) ≤ (n : ℝ) * finKL p q + Real.log 2 :=
    le_trans (mul_le_mul_of_nonneg_right hacc hlogpos.le) h
  have heps' : 0 < 1 - eps := by linarith
  have h2 : Real.log (1 / b) ≤ ((n : ℝ) * finKL p q + Real.log 2) / (1 - eps) := by
    rw [le_div_iff₀ heps']; linarith
  have hinv : Real.log (1 / b) = -Real.log b := by rw [one_div, Real.log_inv]
  have h3 : -(((n : ℝ) * finKL p q + Real.log 2) / (1 - eps)) ≤ Real.log b := by
    linarith
  have h4 := Real.exp_le_exp.mpr h3
  rw [Real.exp_log hb0] at h4
  rwa [← neg_div] at h4

end Formal.Stats.ChernoffStein
