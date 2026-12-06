import Formal.Stats.Divergence
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.Order.Compact

/-!
# Finite-Space KL, χ² and Gibbs Bounds for Proxy Over-Optimization, and Tilting-Curve Phase Transitions

Machine-checked Lean 4 / Mathlib formalization of Gibbs-variational and divergence bounds for proxy
optimization and distribution-shifted selection on finite probability spaces.

## Main results
1. `gibbs_variational_identity` & `donsker_varadhan_bound`: Gibbs–Donsker–Varadhan
   free-energy identity `E_Q[g] - β⁻¹ KL(Q ‖ P₀) = β⁻¹ Λ_g(β) - β⁻¹ KL(Q ‖ P_β)` with strict
   uniqueness of the Gibbs minimizer `Q = P_β`.
2. `gibbs_fluctuation_dissipation`: derivatives along the Gibbs tilting curve `β ↦ P_β`:
   `Λ_g'(β) = E_{P_β}[g]`, `(d/dβ) E_{P_β}[u] = Cov_{P_β}(u, g)`,
   `(d/dβ) E_{P_β}[g] = Var_{P_β}(g) ≥ 0`, and `(d/dβ) KL(P_β ‖ P₀) = β Var_{P_β}(g) ≥ 0`.
3. `bounded_error_kl_bound`: Bernoulli-KL bound for bounded errors via data processing
   (`Formal.Stats.Divergence.binKL_le_finKL`) and its Pinsker corollary.
4. `subgaussian_goodhart_gap`: sub-Gaussian Goodhart gap
   `|E_Q[ε] - μ_ε| ≤ σ √(2 KL(Q ‖ P₀))`.
5. `kl_le_renyi2_le_chi2`, `chi2_ess_goodhart_rescue`, `renyi_lq_goodhart_rescue`:
   divergence hierarchy `KL ≤ ln(1 + χ²) ≤ χ²`, distribution-free finite-variance χ² / Kish-ESS
   bound `|E_Q[ε] - μ_ε| ≤ √Var(ε) √χ²(Q ‖ P₀)` with equality for the extremal error
   `ε* = Q/P₀ - 1`, and general `L^q` / Rényi-`p` Hölder bound.
6. `kl_two_point_variance_separation`: an elementary two-point construction showing that a KL budget alone
   does not bound `E_q[ε]` when only the variance of `ε` under the base law is fixed. The base law
   `p`, the tilt `q` and the error `ε` depend on `(B, σ, M)`. This is a finite-space
   KL-versus-variance statement; it is not the heavy-tail theorem of Kwa et al. (2024,
   arXiv:2407.14503), which concerns a fixed heavy-tailed error distribution (see its docstring).
7. `goodhart_phase_transition`: non-Gaussian finite-space Goodhart phase-transition theorem along
   `β ↦ P_β` proving asymptotic collapse to the proxy-maximizing slice, existence of a strict
   collapse threshold `β_coll`, and an interior global optimum `β* ∈ (0, β_coll)` with exact
   zero-covariance stationarity `Cov_{P_{β*}}(u, g) = 0`.
8. `consensus_goodhart_bound`, `equicorrelated_consensus_floor` & `equicorrelated_uniform_unique`:
   multi-proxy consensus Goodhart certificate, the equicorrelated variance formula with its lower
   bounds (including the echo-chamber floor `ρ σ²`), and the fact that for `ρ < 1`, `σ ≠ 0` the
   uniform weights are the unique minimizers.
9. `cvar_top_alpha_div_bounds` & `cvar_goodhart_and_chernoff`: exact KL and χ² bounds for
   `α`-bounded tilts (`Q ≤ α⁻¹ P₀`, covering top-`α` selection and worst-`α` CVaR), exact
   simultaneous attainment on conditional events, and the Rockafellar–Uryasev / Chernoff ceiling.
-/

open scoped BigOperators

namespace Solved.Stats.Goodhart

open Solved.Stats

/-! ### Core definitions on finite probability spaces -/

/-- Expectation `E_p[f] = ∑ x, p x * f x`. -/
def finMean {α : Type*} [Fintype α] (p f : α → ℝ) : ℝ :=
  ∑ x, p x * f x

/-- Covariance `Cov_p(f, g) = ∑ x, p x * (f x - E_p[f]) * (g x - E_p[g])`. -/
def finCov {α : Type*} [Fintype α] (p f g : α → ℝ) : ℝ :=
  ∑ x, p x * (f x - finMean p f) * (g x - finMean p g)

/-- Variance `Var_p(f) = ∑ x, p x * (f x - E_p[f])²`. -/
def finVar {α : Type*} [Fintype α] (p f : α → ℝ) : ℝ :=
  ∑ x, p x * (f x - finMean p f) ^ 2

/-- Moment generating function `M_g(β) = ∑ x, p x * exp(β * g x)`. -/
noncomputable def finMGF {α : Type*} [Fintype α] (p g : α → ℝ) (β : ℝ) : ℝ :=
  ∑ x, p x * Real.exp (β * g x)

/-- Cumulant generating function (free energy) `Λ_g(β) = ln M_g(β)`. -/
noncomputable def finCGF {α : Type*} [Fintype α] (p g : α → ℝ) (β : ℝ) : ℝ :=
  Real.log (finMGF p g β)

/-- Gibbs / Boltzmann exponential tilt `P_β(x) = p(x) * exp(β g(x)) / M_g(β)`. -/
noncomputable def gibbsTilt {α : Type*} [Fintype α] (p g : α → ℝ) (β : ℝ) (x : α) : ℝ :=
  p x * Real.exp (β * g x) / finMGF p g β

/-- Pearson χ²-divergence `χ²(q ‖ p) = ∑ x, p(x) * (q(x)/p(x) - 1)²`. -/
noncomputable def finChi2 {α : Type*} [Fintype α] (q p : α → ℝ) : ℝ :=
  ∑ x, p x * (q x / p x - 1) ^ 2

/-- Rényi-2 divergence `D_2(q ‖ p) = ln (∑ x, q(x)² / p(x))`. -/
noncomputable def finRenyi2 {α : Type*} [Fintype α] (q p : α → ℝ) : ℝ :=
  Real.log (∑ x, q x ^ 2 / p x)

/-- Relative Kish effective sample size `ESS_rel(q ‖ p) = (∑ x, q(x)² / p(x))⁻¹`. -/
noncomputable def finRelESS {α : Type*} [Fintype α] (q p : α → ℝ) : ℝ :=
  (∑ x, q x ^ 2 / p x)⁻¹

/-- Order-`r` Rényi divergence `D_r(q ‖ p) = (r - 1)⁻¹ ln (∑ x, p(x) * (q(x)/p(x))^r)`. -/
noncomputable def finRenyi {α : Type*} [Fintype α] (r : ℝ) (q p : α → ℝ) : ℝ :=
  (1 / (r - 1)) * Real.log (∑ x, p x * (q x / p x) ^ r)

/-! ### Basic properties of moments, MGF, and Gibbs tilts -/

lemma finCov_self {α : Type*} [Fintype α] (p f : α → ℝ) :
    finCov p f f = finVar p f := by
  unfold finCov finVar
  refine Finset.sum_congr rfl fun x _ => by ring

lemma finVar_nonneg {α : Type*} [Fintype α] {p : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (f : α → ℝ) :
    0 ≤ finVar p f :=
  Finset.sum_nonneg fun x _ => mul_nonneg (hp0 x) (sq_nonneg _)

lemma finCov_eq_mean_mul_sub {α : Type*} [Fintype α] {p : α → ℝ} (hp1 : ∑ x, p x = 1)
    (f g : α → ℝ) :
    finCov p f g = ∑ x, p x * f x * g x - finMean p f * finMean p g := by
  unfold finCov finMean
  have hexp : ∀ x, p x * (f x - ∑ y, p y * f y) * (g x - ∑ y, p y * g y)
      = p x * f x * g x
        - (∑ y, p y * g y) * (p x * f x)
        - (∑ y, p y * f y) * (p x * g x)
        + ((∑ y, p y * f y) * (∑ y, p y * g y)) * p x := fun x => by ring
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp1, mul_one]
  ring

lemma finMGF_pos {α : Type*} [Fintype α] {p : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1) (g : α → ℝ) (β : ℝ) :
    0 < finMGF p g β := by
  have hne : ∃ x : α, 0 < p x := by
    by_contra hall
    push Not at hall
    have hzero : ∀ x, p x = 0 := fun x => le_antisymm (hall x) (hp0 x)
    have : ∑ x, p x = 0 := Finset.sum_eq_zero fun x _ => hzero x
    linarith
  obtain ⟨x₀, hx₀⟩ := hne
  unfold finMGF
  exact Finset.sum_pos' (fun x _ => mul_nonneg (hp0 x) (le_of_lt (Real.exp_pos _)))
    ⟨x₀, Finset.mem_univ _, mul_pos hx₀ (Real.exp_pos _)⟩

lemma gibbsTilt_nonneg {α : Type*} [Fintype α] {p : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1) (g : α → ℝ) (β : ℝ) (x : α) :
    0 ≤ gibbsTilt p g β x :=
  div_nonneg (mul_nonneg (hp0 x) (le_of_lt (Real.exp_pos _))) (le_of_lt (finMGF_pos hp0 hp1 g β))

lemma gibbsTilt_pos {α : Type*} [Fintype α] {p : α → ℝ}
    (hp0 : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1) (g : α → ℝ) (β : ℝ) (x : α) :
    0 < gibbsTilt p g β x :=
  div_pos (mul_pos (hp0 x) (Real.exp_pos _))
    (finMGF_pos (fun y => le_of_lt (hp0 y)) hp1 g β)

lemma gibbsTilt_sum_eq_one {α : Type*} [Fintype α] {p : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1) (g : α → ℝ) (β : ℝ) :
    ∑ x, gibbsTilt p g β x = 1 := by
  unfold gibbsTilt
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (finMGF_pos hp0 hp1 g β))

lemma gibbsTilt_zero {α : Type*} [Fintype α] {p : α → ℝ} (hp1 : ∑ x, p x = 1) (g : α → ℝ) :
    gibbsTilt p g 0 = p := by
  ext x
  unfold gibbsTilt finMGF
  simp [hp1]

lemma finChi2_eq_sum_sq_div_sub_one {α : Type*} [Fintype α] {q p : α → ℝ}
    (hp : ∀ x, 0 < p x) (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) :
    finChi2 q p = (∑ x, q x ^ 2 / p x) - 1 := by
  unfold finChi2
  have hterm : ∀ x, p x * (q x / p x - 1) ^ 2 = q x ^ 2 / p x - 2 * q x + p x := by
    intro x
    have hpx : p x ≠ 0 := ne_of_gt (hp x)
    field_simp [hpx]
    ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq1, hp1]
  ring

lemma finChi2_nonneg {α : Type*} [Fintype α] {q p : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) :
    0 ≤ finChi2 q p :=
  Finset.sum_nonneg fun x _ => mul_nonneg (hp0 x) (sq_nonneg _)

/-! ### Part 1: Exact Gibbs–Donsker–Varadhan Variational Identity & Fluctuation–Dissipation -/

/-- **Theorem 1a (Exact Gibbs–Donsker–Varadhan free-energy identity & uniqueness)**:
For every positive base distribution `p`, observable `g`, inverse temperature `β > 0`, and
candidate distribution `q`:
1. `E_q[g] - β⁻¹ KL(q ‖ p) = β⁻¹ Λ_g(β) - β⁻¹ KL(q ‖ P_β)`,
2. `E_q[g] - β⁻¹ KL(q ‖ p) ≤ β⁻¹ Λ_g(β)`,
3. Equality holds iff `q = P_β`. -/
theorem gibbs_variational_identity {α : Type*} [Fintype α] {q p g : α → ℝ} {β : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) (hβ : 0 < β) :
    (finMean q g - (1 / β) * finKL q p
        = (1 / β) * finCGF p g β - (1 / β) * finKL q (gibbsTilt p g β))
      ∧ finMean q g - (1 / β) * finKL q p ≤ (1 / β) * finCGF p g β
      ∧ (finMean q g - (1 / β) * finKL q p = (1 / β) * finCGF p g β ↔ q = gibbsTilt p g β) := by
  have hp_nn : ∀ x, 0 ≤ p x := fun x => le_of_lt (hp0 x)
  have hM_pos : 0 < finMGF p g β := finMGF_pos hp_nn hp1 g β
  have hPb_pos : ∀ x, 0 < gibbsTilt p g β x := gibbsTilt_pos hp0 hp1 g β
  have hPb_nn : ∀ x, 0 ≤ gibbsTilt p g β x := fun x => le_of_lt (hPb_pos x)
  have hPb_sum : ∑ x, gibbsTilt p g β x = 1 := gibbsTilt_sum_eq_one hp_nn hp1 g β
  have hkl_diff : finKL q (gibbsTilt p g β) = finKL q p - β * finMean q g + finCGF p g β := by
    unfold finKL finMean finCGF gibbsTilt
    have hterm : ∀ x, q x * Real.log (q x / (p x * Real.exp (β * g x) / finMGF p g β))
        = q x * Real.log (q x / p x) - β * (q x * g x) + q x * Real.log (finMGF p g β) := by
      intro x
      by_cases hqx : q x = 0
      · simp [hqx]
      · have hqx_pos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqx)
        have hpx_pos : 0 < p x := hp0 x
        have hrew : q x / (p x * Real.exp (β * g x) / finMGF p g β)
            = (q x / p x) * finMGF p g β / Real.exp (β * g x) := by
          field_simp [ne_of_gt hpx_pos, ne_of_gt hM_pos, ne_of_gt (Real.exp_pos (β * g x))]
        rw [hrew, Real.log_div (ne_of_gt (mul_pos (div_pos hqx_pos hpx_pos) hM_pos))
              (ne_of_gt (Real.exp_pos _)),
            Real.log_mul (ne_of_gt (div_pos hqx_pos hpx_pos)) (ne_of_gt hM_pos),
            Real.log_exp]
        ring
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, hq1, one_mul]
  have hident : finMean q g - (1 / β) * finKL q p
      = (1 / β) * finCGF p g β - (1 / β) * finKL q (gibbsTilt p g β) := by
    rw [hkl_diff]
    field_simp [ne_of_gt hβ]
    ring
  have hkl_nn : 0 ≤ finKL q (gibbsTilt p g β) :=
    finKL_nonneg hq0 hPb_nn hq1 hPb_sum (fun x _ => hPb_pos x)
  have hle : finMean q g - (1 / β) * finKL q p ≤ (1 / β) * finCGF p g β := by
    rw [hident]
    have : 0 ≤ (1 / β) * finKL q (gibbsTilt p g β) := mul_nonneg (by positivity) hkl_nn
    linarith
  have heq_iff :
      finMean q g - (1 / β) * finKL q p = (1 / β) * finCGF p g β ↔ q = gibbsTilt p g β := by
    rw [hident]
    constructor
    · intro heq
      have hzero : finKL q (gibbsTilt p g β) = 0 := by
        have h1 : (1 / β) * finKL q (gibbsTilt p g β) = 0 := by linarith
        rcases mul_eq_zero.mp h1 with h | h
        · exfalso; exact (ne_of_gt (one_div_pos.mpr hβ)) h
        · exact h
      -- Prove q = gibbsTilt p g β from strictness of log(x) ≤ x - 1 (equality iff x = 1)
      have hterm_nonneg : ∀ x, 0 ≤ q x * Real.log (q x / gibbsTilt p g β x)
          + gibbsTilt p g β x - q x := by
        intro x
        by_cases hqx : q x = 0
        · simp [hqx]; exact hPb_nn x
        · have hqx_pos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqx)
          have hlog := Real.log_le_sub_one_of_pos (div_pos (hPb_pos x) hqx_pos)
          have hneg : -Real.log (q x / gibbsTilt p g β x) ≤ gibbsTilt p g β x / q x - 1 := by
            rwa [← Real.log_inv, inv_div]
          have hmul := mul_le_mul_of_nonneg_left hneg (le_of_lt hqx_pos)
          have hcancel : q x * (gibbsTilt p g β x / q x - 1) = gibbsTilt p g β x - q x := by
            field_simp [ne_of_gt hqx_pos]
          linarith
      have hsum_zero : ∑ x, (q x * Real.log (q x / gibbsTilt p g β x)
          + gibbsTilt p g β x - q x) = 0 := by
        simp_rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
        change finKL q (gibbsTilt p g β) + ∑ x, gibbsTilt p g β x - ∑ x, q x = 0
        rw [hzero, hPb_sum, hq1]; ring
      have hall_zero := (Finset.sum_eq_zero_iff_of_nonneg (fun x _ => hterm_nonneg x)).mp hsum_zero
      ext x
      have hx0 := hall_zero x (Finset.mem_univ x)
      by_cases hqx : q x = 0
      · simp [hqx] at hx0
        linarith [hPb_pos x]
      · have hqx_pos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqx)
        have hrat_pos : 0 < gibbsTilt p g β x / q x := div_pos (hPb_pos x) hqx_pos
        have hlog_eq : Real.log (gibbsTilt p g β x / q x) = gibbsTilt p g β x / q x - 1 := by
          have hneg : Real.log (gibbsTilt p g β x / q x) = -Real.log (q x / gibbsTilt p g β x) := by
            rw [← Real.log_inv, inv_div]
          have h1 : q x * Real.log (gibbsTilt p g β x / q x) = gibbsTilt p g β x - q x := by
            rw [hneg]; linarith
          have h2 : q x * (gibbsTilt p g β x / q x - 1) = gibbsTilt p g β x - q x := by
            field_simp [ne_of_gt hqx_pos]
          exact mul_left_cancel₀ (ne_of_gt hqx_pos) (by linarith)
        have hrat_one : gibbsTilt p g β x / q x = 1 := by
          by_contra hne
          have hlt := Real.log_lt_sub_one_of_pos hrat_pos hne
          linarith
        exact ((div_eq_one_iff_eq (ne_of_gt hqx_pos)).mp hrat_one).symm
    · intro hqeq
      rw [hqeq]
      have hzero : finKL (gibbsTilt p g β) (gibbsTilt p g β) = 0 := by
        unfold finKL
        refine Finset.sum_eq_zero fun x _ => ?_
        rw [div_self (ne_of_gt (hPb_pos x)), Real.log_one, mul_zero]
      rw [hzero, mul_zero, sub_zero]
  exact ⟨hident, hle, heq_iff⟩

/-- **Corollary 1b (Donsker–Varadhan variational inequality)**:
For all `β > 0`, `E_q[g] ≤ (Λ_g(β) + KL(q ‖ p)) / β`. -/
theorem donsker_varadhan_bound {α : Type*} [Fintype α] {q p g : α → ℝ} {β : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) (hβ : 0 < β) :
    finMean q g ≤ (finCGF p g β + finKL q p) / β := by
  have h := (gibbs_variational_identity (g := g) hq0 hp0 hq1 hp1 hβ).2.1
  rw [one_div, ← div_eq_inv_mul, ← div_eq_inv_mul] at h
  linarith [add_div (finCGF p g β) (finKL q p) β]

/-- **Theorem 1c (Exact Gibbs fluctuation–dissipation & covariance derivatives)**:
Along the Gibbs tilting curve `β ↦ P_β`:
1. `d/dβ Λ_g(β) = E_{P_β}[g]`,
2. `d/dβ E_{P_β}[u] = Cov_{P_β}(u, g)` for every observable `u`,
3. `d/dβ E_{P_β}[g] = Var_{P_β}(g) ≥ 0`,
4. `d/dβ KL(P_β ‖ p) = β Var_{P_β}(g)`. -/
theorem gibbs_fluctuation_dissipation {α : Type*} [Fintype α] {p g u : α → ℝ}
    (hp0 : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1) (β : ℝ) :
    HasDerivAt (fun t => finCGF p g t) (finMean (gibbsTilt p g β) g) β
      ∧ HasDerivAt (fun t => finMean (gibbsTilt p g t) u) (finCov (gibbsTilt p g β) u g) β
      ∧ HasDerivAt (fun t => finMean (gibbsTilt p g t) g) (finVar (gibbsTilt p g β) g) β
      ∧ HasDerivAt (fun t => finKL (gibbsTilt p g t) p) (β * finVar (gibbsTilt p g β) g) β := by
  have hp_nn : ∀ x, 0 ≤ p x := fun x => le_of_lt (hp0 x)
  have hM_pos : ∀ t, 0 < finMGF p g t := fun t => finMGF_pos hp_nn hp1 g t
  have hPb_sum : ∑ x, gibbsTilt p g β x = 1 := gibbsTilt_sum_eq_one hp_nn hp1 g β
  -- Derivative of M(t) = ∑ x, p x * exp(t * g x)
  have hM_deriv : HasDerivAt (fun t => finMGF p g t)
      (∑ x, p x * Real.exp (β * g x) * g x) β := by
    have hterm : ∀ x ∈ (Finset.univ : Finset α),
        HasDerivAt (fun t => p x * Real.exp (t * g x)) (p x * Real.exp (β * g x) * g x) β := by
      intro x _
      have h1 : HasDerivAt (fun t : ℝ => t * g x) (g x) β := by
        simpa using (hasDerivAt_id' β).mul_const (g x)
      convert (h1.exp).const_mul (p x) using 1
      ring
    simpa only [finMGF] using HasDerivAt.fun_sum hterm
  -- 1. Derivative of Λ_g(t) = log M(t)
  have hCGF_deriv : HasDerivAt (fun t => finCGF p g t) (finMean (gibbsTilt p g β) g) β := by
    have hlog := hM_deriv.log (ne_of_gt (hM_pos β))
    change HasDerivAt (fun t => Real.log (finMGF p g t)) (finMean (gibbsTilt p g β) g) β
    convert hlog using 1
    unfold finMean gibbsTilt
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => by ring
  -- 2. Derivative of E_{P_t}[u] = (∑ x, p x * exp(t * g x) * u x) / M(t)
  have hMean_deriv : ∀ f : α → ℝ,
      HasDerivAt (fun t => finMean (gibbsTilt p g t) f) (finCov (gibbsTilt p g β) f g) β := by
    intro f
    let N : ℝ → ℝ := fun t => ∑ x, p x * Real.exp (t * g x) * f x
    have hN_deriv : HasDerivAt N (∑ x, p x * Real.exp (β * g x) * f x * g x) β := by
      have hterm : ∀ x ∈ (Finset.univ : Finset α),
          HasDerivAt (fun t => p x * Real.exp (t * g x) * f x)
            (p x * Real.exp (β * g x) * f x * g x) β := by
        intro x _
        have h1 : HasDerivAt (fun t : ℝ => t * g x) (g x) β := by
          simpa using (hasDerivAt_id' β).mul_const (g x)
        convert ((h1.exp).const_mul (p x)).mul_const (f x) using 1
        ring
      simpa only [N] using HasDerivAt.fun_sum hterm
    have hfun_eq : (fun t => finMean (gibbsTilt p g t) f) = fun t => N t / finMGF p g t := by
      ext t
      unfold finMean gibbsTilt
      dsimp only [N]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hfun_eq]
    convert hN_deriv.div hM_deriv (ne_of_gt (hM_pos β)) using 1
    rw [finCov_eq_mean_mul_sub hPb_sum]
    have hMne : finMGF p g β ≠ 0 := ne_of_gt (hM_pos β)
    have hfg : ∑ x, gibbsTilt p g β x * f x * g x
        = (∑ x, p x * Real.exp (β * g x) * f x * g x) / finMGF p g β := by
      unfold gibbsTilt; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    have hf : finMean (gibbsTilt p g β) f = N β / finMGF p g β := by
      unfold finMean gibbsTilt; dsimp only [N]; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    have hg : finMean (gibbsTilt p g β) g
        = (∑ x, p x * Real.exp (β * g x) * g x) / finMGF p g β := by
      unfold finMean gibbsTilt; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hfg, hf, hg]
    field_simp [hMne]
  have hu_deriv := hMean_deriv u
  have hg_deriv : HasDerivAt (fun t => finMean (gibbsTilt p g t) g)
      (finVar (gibbsTilt p g β) g) β := by
    rw [← finCov_self]
    exact hMean_deriv g
  -- 4. KL(P_t ‖ p) = t * E_{P_t}[g] - Λ_g(t)
  have hKL_eq : ∀ t, finKL (gibbsTilt p g t) p = t * finMean (gibbsTilt p g t) g - finCGF p g t := by
    intro t
    have hM_t := hM_pos t
    have hsum_t : ∑ x, gibbsTilt p g t x = 1 := gibbsTilt_sum_eq_one hp_nn hp1 g t
    unfold finKL finMean finCGF
    have hterm : ∀ x, gibbsTilt p g t x * Real.log (gibbsTilt p g t x / p x)
        = t * (gibbsTilt p g t x * g x) - gibbsTilt p g t x * Real.log (finMGF p g t) := by
      intro x
      have hrat : gibbsTilt p g t x / p x = Real.exp (t * g x) / finMGF p g t := by
        unfold gibbsTilt
        field_simp [ne_of_gt (hp0 x), ne_of_gt hM_t]
      rw [hrat, Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt hM_t), Real.log_exp]
      ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hsum_t, one_mul]
  have hKL_deriv : HasDerivAt (fun t => finKL (gibbsTilt p g t) p)
      (β * finVar (gibbsTilt p g β) g) β := by
    have hfun : (fun t => finKL (gibbsTilt p g t) p)
        = fun t => t * finMean (gibbsTilt p g t) g - finCGF p g t := funext hKL_eq
    rw [hfun]
    have hprod := (hasDerivAt_id' β).mul hg_deriv
    convert hprod.sub hCGF_deriv using 1
    ring
  exact ⟨hCGF_deriv, hu_deriv, hg_deriv, hKL_deriv⟩

/-! ### Part 2: Non-Asymptotic Goodhart Gap Hierarchy (Bounded, Sub-Gaussian, χ²/ESS, Rényi) -/

/-- **Theorem 2a (Bernoulli-KL bound for bounded errors, by data processing, & Pinsker corollary)**:
For any proxy error `ε` bounded in `[a, b]` (`a < b`) with non-degenerate baseline mean
`a < E_p[ε] < b`, every tilted distribution `q` obeys:
1. Data-processing bound (not Sanov's theorem):
   `binKL ((E_q[ε] - a)/(b - a)) ((E_p[ε] - a)/(b - a)) ≤ KL(q ‖ p)`,
2. Explicit closed-form corollary:
   `|E_q[ε] - E_p[ε]| ≤ (b - a) * √(KL(q ‖ p) / 2)`. -/
theorem bounded_error_kl_bound {α : Type*} [Fintype α] {q p ε : α → ℝ} {a b : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1)
    (hab : a < b) (hε_lo : ∀ x, a ≤ ε x) (hε_hi : ∀ x, ε x ≤ b)
    (hμ_lo : a < finMean p ε) (hμ_hi : finMean p ε < b) :
    binKL ((finMean q ε - a) / (b - a)) ((finMean p ε - a) / (b - a)) ≤ finKL q p
      ∧ |finMean q ε - finMean p ε| ≤ (b - a) * Real.sqrt (finKL q p / 2) := by
  have hba : 0 < b - a := sub_pos.mpr hab
  let φ : α → ℝ := fun x => (ε x - a) / (b - a)
  have hφ0 : ∀ x, 0 ≤ φ x := fun x => div_nonneg (sub_nonneg.mpr (hε_lo x)) (le_of_lt hba)
  have hφ1 : ∀ x, φ x ≤ 1 := fun x => (div_le_one hba).mpr (by linarith [hε_hi x])
  have hφ_q : ∑ x, φ x * q x = (finMean q ε - a) / (b - a) := by
    unfold finMean; dsimp only [φ]
    have : ∑ x, (ε x - a) / (b - a) * q x = (∑ x, q x * ε x - a * ∑ x, q x) / (b - a) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [this, hq1, mul_one]
  have hφ_p : ∑ x, φ x * p x = (finMean p ε - a) / (b - a) := by
    unfold finMean; dsimp only [φ]
    have : ∑ x, (ε x - a) / (b - a) * p x = (∑ x, p x * ε x - a * ∑ x, p x) / (b - a) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [this, hp1, mul_one]
  have hb0' : 0 < (finMean p ε - a) / (b - a) := div_pos (sub_pos.mpr hμ_lo) hba
  have hb1' : (finMean p ε - a) / (b - a) < 1 := (div_lt_one hba).mpr (by linarith)
  have hb0 : 0 < ∑ x, φ x * p x := by rwa [hφ_p]
  have hb1 : ∑ x, φ x * p x < 1 := by rwa [hφ_p]
  have hsanov : binKL ((finMean q ε - a) / (b - a)) ((finMean p ε - a) / (b - a)) ≤ finKL q p := by
    rw [← hφ_q, ← hφ_p]
    exact binKL_le_finKL hq0 (fun x => le_of_lt (hp0 x)) hq1 hp1 (fun x _ => hp0 x) hφ0 hφ1 hb0 hb1
  have ha0 : 0 ≤ (finMean q ε - a) / (b - a) := by
    rw [← hφ_q]; exact Finset.sum_nonneg fun x _ => mul_nonneg (hφ0 x) (hq0 x)
  have ha1 : (finMean q ε - a) / (b - a) ≤ 1 := by
    rw [← hφ_q]
    calc ∑ x, φ x * q x ≤ ∑ x, 1 * q x :=
            Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_right (hφ1 x) (hq0 x)
      _ = 1 := by simp [hq1]
  have hpinsk := two_mul_sq_le_binKL ha0 ha1 hb0' hb1'
  have hsq : ((finMean q ε - finMean p ε) / (b - a)) ^ 2 ≤ finKL q p / 2 := by
    have hdiff : (finMean q ε - a) / (b - a) - (finMean p ε - a) / (b - a)
        = (finMean q ε - finMean p ε) / (b - a) := by ring
    rw [hdiff] at hpinsk
    linarith
  have hkl_nn : 0 ≤ finKL q p :=
    finKL_nonneg hq0 (fun x => le_of_lt (hp0 x)) hq1 hp1 (fun x _ => hp0 x)
  have habs_div : |(finMean q ε - finMean p ε) / (b - a)| ≤ Real.sqrt (finKL q p / 2) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hsq
  rw [abs_div, abs_of_pos hba, div_le_iff₀ hba] at habs_div
  exact ⟨hsanov, by linarith⟩

/-- **Theorem 2b (Non-asymptotic sub-Gaussian Goodhart gap)**:
If the centered proxy error `ε - μ_ε` is two-sided `σ`-sub-Gaussian under `p`
(`Λ_{±(ε - μ_ε)}(λ) ≤ (1/2) σ² λ²` for all `λ > 0`, `σ ≥ 0`), then for EVERY tilted
distribution `q`:
`|E_q[ε] - E_p[ε]| ≤ σ * √(2 * KL(q ‖ p))`. -/
theorem subgaussian_goodhart_gap {α : Type*} [Fintype α] {q p ε : α → ℝ} {σ : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) (hσ : 0 ≤ σ)
    (hsg_pos : ∀ l : ℝ, 0 < l → finCGF p (fun x => ε x - finMean p ε) l ≤ (1 / 2) * σ ^ 2 * l ^ 2)
    (hsg_neg : ∀ l : ℝ, 0 < l → finCGF p (fun x => -(ε x - finMean p ε)) l ≤ (1 / 2) * σ ^ 2 * l ^ 2) :
    |finMean q ε - finMean p ε| ≤ σ * Real.sqrt (2 * finKL q p) := by
  have hkl_nn : 0 ≤ finKL q p :=
    finKL_nonneg hq0 (fun x => le_of_lt (hp0 x)) hq1 hp1 (fun x _ => hp0 x)
  have honesided : ∀ (f : α → ℝ),
      (∀ l : ℝ, 0 < l → finCGF p f l ≤ (1 / 2) * σ ^ 2 * l ^ 2) →
      finMean q f ≤ σ * Real.sqrt (2 * finKL q p) := by
    intro f hsg
    by_cases hσ0 : σ = 0
    · subst hσ0
      by_contra hlt
      push Not at hlt
      have hpos : 0 < finMean q f := by simpa using hlt
      let l : ℝ := (finKL q p + 1) / finMean q f
      have hl : 0 < l := div_pos (by linarith) hpos
      have hdv := donsker_varadhan_bound hq0 hp0 hq1 hp1 hl (g := f)
      have hcgf : finCGF p f l ≤ 0 := by simpa using hsg l hl
      have hbd : finMean q f ≤ finKL q p / l := by
        have hle : (finCGF p f l + finKL q p) / l ≤ (0 + finKL q p) / l :=
          div_le_div_of_nonneg_right (by linarith) (le_of_lt hl)
        rw [zero_add] at hle
        linarith
      have hkl_div : finKL q p / l = finKL q p * finMean q f / (finKL q p + 1) := by
        dsimp only [l]; field_simp [ne_of_gt hpos, ne_of_gt (show 0 < finKL q p + 1 by linarith)]
      rw [hkl_div] at hbd
      have hmul : finMean q f * (finKL q p + 1) ≤ finKL q p * finMean q f :=
        (le_div_iff₀ (by linarith)).mp hbd
      nlinarith
    · have hσ_pos : 0 < σ := lt_of_le_of_ne hσ (Ne.symm hσ0)
      by_cases hkl0 : finKL q p = 0
      · -- Show finMean q f ≤ 0 by taking l → 0+
        by_contra hlt
        push Not at hlt
        have hpos : 0 < finMean q f := by simpa [hkl0] using hlt
        let l : ℝ := finMean q f / σ ^ 2
        have hl : 0 < l := div_pos hpos (sq_pos_of_pos hσ_pos)
        have hdv := donsker_varadhan_bound hq0 hp0 hq1 hp1 hl (g := f)
        have hcgf := hsg l hl
        rw [hkl0, add_zero] at hdv
        have h1 : finMean q f ≤ (1 / 2) * σ ^ 2 * l := by
          have : (1 / 2) * σ ^ 2 * l ^ 2 / l = (1 / 2) * σ ^ 2 * l := by
            field_simp [ne_of_gt hl]
          linarith [div_le_div_of_nonneg_right hcgf (le_of_lt hl)]
        have h2 : (1 / 2) * σ ^ 2 * l = finMean q f / 2 := by
          dsimp only [l]; field_simp [ne_of_gt hσ_pos]
        linarith
      · have hkl_pos : 0 < finKL q p := lt_of_le_of_ne hkl_nn (Ne.symm hkl0)
        let l : ℝ := Real.sqrt (2 * finKL q p) / σ
        have hl : 0 < l := div_pos (Real.sqrt_pos.mpr (by linarith)) hσ_pos
        have hdv := donsker_varadhan_bound hq0 hp0 hq1 hp1 hl (g := f)
        have hcgf := hsg l hl
        have hle : finMean q f ≤ ((1 / 2) * σ ^ 2 * l ^ 2 + finKL q p) / l :=
          le_trans hdv (div_le_div_of_nonneg_right (by linarith) (le_of_lt hl))
        have heval : ((1 / 2) * σ ^ 2 * l ^ 2 + finKL q p) / l = σ * Real.sqrt (2 * finKL q p) := by
          dsimp only [l]
          have hsq : Real.sqrt (2 * finKL q p) ^ 2 = 2 * finKL q p := Real.sq_sqrt (by linarith)
          have hsr_ne : Real.sqrt (2 * finKL q p) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by linarith))
          field_simp [ne_of_gt hσ_pos, hsr_ne]
          nlinarith [hsq]
        linarith
  have h1 := honesided (fun x => ε x - finMean p ε) hsg_pos
  have h2 := honesided (fun x => -(ε x - finMean p ε)) hsg_neg
  have hm1 : finMean q (fun x => ε x - finMean p ε) = finMean q ε - finMean p ε := by
    unfold finMean
    simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hq1, one_mul]
  have hm2 : finMean q (fun x => -(ε x - finMean p ε)) = -(finMean q ε - finMean p ε) := by
    rw [← hm1]; unfold finMean; simp_rw [mul_neg, Finset.sum_neg_distrib]
  rw [hm1] at h1
  rw [hm2] at h2
  exact abs_le.mpr ⟨by linarith, h1⟩

/-- **Theorem 2c (Divergence hierarchy: KL ≤ Rényi-2 ≤ χ²)**:
For every distribution `q` and positive base distribution `p`:
`0 ≤ KL(q ‖ p) ≤ D_2(q ‖ p) = ln(1 + χ²(q ‖ p)) ≤ χ²(q ‖ p)`. -/
theorem kl_le_renyi2_le_chi2 {α : Type*} [Fintype α] {q p : α → ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) :
    0 ≤ finKL q p
      ∧ finKL q p ≤ finRenyi2 q p
      ∧ finRenyi2 q p = Real.log (1 + finChi2 q p)
      ∧ finRenyi2 q p ≤ finChi2 q p := by
  have hp_nn : ∀ x, 0 ≤ p x := fun x => le_of_lt (hp0 x)
  have hkl_nn : 0 ≤ finKL q p := finKL_nonneg hq0 hp_nn hq1 hp1 (fun x _ => hp0 x)
  have hchi2_nn : 0 ≤ finChi2 q p := finChi2_nonneg hp_nn
  have hsum_eq : ∑ x, q x ^ 2 / p x = 1 + finChi2 q p := by
    linarith [finChi2_eq_sum_sq_div_sub_one hp0 hq1 hp1]
  have hsum_pos : 0 < ∑ x, q x ^ 2 / p x := by linarith
  have hrenyi_eq : finRenyi2 q p = Real.log (1 + finChi2 q p) := by
    unfold finRenyi2; rw [hsum_eq]
  -- KL(q ‖ p) ≤ ln(∑ q²/p) via Jensen on log: ∑ q log(q/p) - log(∑ q²/p) = ∑ q log((q/p)/(∑ q²/p)) ≤ 0
  have hkl_le_r2 : finKL q p ≤ finRenyi2 q p := by
    unfold finKL finRenyi2
    have hdiff : ∑ x, q x * Real.log (q x / p x) - Real.log (∑ y, q y ^ 2 / p y)
        = ∑ x, q x * (Real.log (q x / p x) - Real.log (∑ y, q y ^ 2 / p y)) := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hq1, one_mul]
    have hterm_le : ∀ x, q x * (Real.log (q x / p x) - Real.log (∑ y, q y ^ 2 / p y))
        ≤ q x ^ 2 / p x / (∑ y, q y ^ 2 / p y) - q x := by
      intro x
      by_cases hqx : q x = 0
      · simp [hqx]
      · have hqx_pos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqx)
        have hrat_pos : 0 < (q x / p x) / (∑ y, q y ^ 2 / p y) :=
          div_pos (div_pos hqx_pos (hp0 x)) hsum_pos
        have hlog := Real.log_le_sub_one_of_pos hrat_pos
        rw [Real.log_div (ne_of_gt (div_pos hqx_pos (hp0 x))) (ne_of_gt hsum_pos)] at hlog
        have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hqx_pos)
        have heq : q x * ((q x / p x) / (∑ y, q y ^ 2 / p y) - 1)
            = q x ^ 2 / p x / (∑ y, q y ^ 2 / p y) - q x := by ring
        linarith
    have hsum_le : ∑ x, q x * (Real.log (q x / p x) - Real.log (∑ y, q y ^ 2 / p y))
        ≤ ∑ x, (q x ^ 2 / p x / (∑ y, q y ^ 2 / p y) - q x) :=
      Finset.sum_le_sum fun x _ => hterm_le x
    have hrhs_zero : ∑ x, (q x ^ 2 / p x / (∑ y, q y ^ 2 / p y) - q x) = 0 := by
      rw [Finset.sum_sub_distrib, ← Finset.sum_div, div_self (ne_of_gt hsum_pos), hq1, sub_self]
    linarith
  have hr2_le_chi2 : finRenyi2 q p ≤ finChi2 q p := by
    rw [hrenyi_eq]
    linarith [Real.log_le_sub_one_of_pos (show (0 : ℝ) < 1 + finChi2 q p by linarith)]
  exact ⟨hkl_nn, hkl_le_r2, hrenyi_eq, hr2_le_chi2⟩

/-- **Theorem 2d (Finite-variance χ² / Kish-ESS Goodhart rescue & exact attainment)**:
Requires ONLY finite variance (ZERO sub-Gaussian or MGF assumption!):
1. For EVERY `ε : α → ℝ` and every tilted distribution `q`:
   `|E_q[ε] - E_p[ε]| ≤ √(Var_p(ε)) * √(χ²(q ‖ p))`,
   and equivalently `χ²(q ‖ p) = (ESS_rel(q ‖ p))⁻¹ - 1 = exp(D_2(q ‖ p)) - 1`.
2. **Exact attainment:** For every `q`, choosing `ε*(x) = q(x)/p(x) - 1` yields
   `E_p[ε*] = 0`, `Var_p(ε*) = χ²(q ‖ p)`, and exact equality
   `E_q[ε*] - E_p[ε*] = √(Var_p(ε*)) * √(χ²(q ‖ p))`. -/
theorem chi2_ess_goodhart_rescue {α : Type*} [Fintype α] {q p : α → ℝ}
    (hp0 : ∀ x, 0 < p x) (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) :
    (∀ ε : α → ℝ,
        |finMean q ε - finMean p ε| ≤ Real.sqrt (finVar p ε) * Real.sqrt (finChi2 q p))
      ∧ finChi2 q p = (finRelESS q p)⁻¹ - 1
      ∧ (let εs : α → ℝ := fun x => q x / p x - 1
         finMean p εs = 0 ∧ finVar p εs = finChi2 q p
           ∧ finMean q εs - finMean p εs = Real.sqrt (finVar p εs) * Real.sqrt (finChi2 q p)) := by
  have hp_nn : ∀ x, 0 ≤ p x := fun x => le_of_lt (hp0 x)
  have hchi2_nn : 0 ≤ finChi2 q p := finChi2_nonneg hp_nn
  have hbound : ∀ ε : α → ℝ,
      |finMean q ε - finMean p ε| ≤ Real.sqrt (finVar p ε) * Real.sqrt (finChi2 q p) := by
    intro ε
    have hdiff : finMean q ε - finMean p ε
        = ∑ x, (Real.sqrt (p x) * (ε x - finMean p ε)) * (Real.sqrt (p x) * (q x / p x - 1)) := by
      have hterm : ∀ x,
          (Real.sqrt (p x) * (ε x - finMean p ε)) * (Real.sqrt (p x) * (q x / p x - 1))
            = (q x - p x) * (ε x - finMean p ε) := by
        intro x
        have hsq : Real.sqrt (p x) * Real.sqrt (p x) = p x := Real.mul_self_sqrt (hp_nn x)
        have hpx : p x ≠ 0 := ne_of_gt (hp0 x)
        calc (Real.sqrt (p x) * (ε x - finMean p ε)) * (Real.sqrt (p x) * (q x / p x - 1))
            = (Real.sqrt (p x) * Real.sqrt (p x)) * (ε x - finMean p ε) * (q x / p x - 1) := by ring
          _ = p x * (ε x - finMean p ε) * (q x / p x - 1) := by rw [hsq]
          _ = (q x - p x) * (ε x - finMean p ε) := by field_simp [hpx]
      simp_rw [hterm]
      have hexp : ∑ x, (q x - p x) * (ε x - finMean p ε)
          = (∑ x, q x * ε x) - (∑ x, p x * ε x) - finMean p ε * ((∑ x, q x) - (∑ x, p x)) := by
        have h1 : ∀ x, (q x - p x) * (ε x - finMean p ε)
            = q x * ε x - p x * ε x - finMean p ε * (q x - p x) := fun x => by ring
        simp_rw [h1, Finset.sum_sub_distrib, ← Finset.mul_sum]
        rw [Finset.sum_sub_distrib]
      rw [hexp, hq1, hp1]; unfold finMean; ring
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset α)
      (fun x => Real.sqrt (p x) * (ε x - finMean p ε))
      (fun x => Real.sqrt (p x) * (q x / p x - 1))
    have hs1 : ∑ x, (Real.sqrt (p x) * (ε x - finMean p ε)) ^ 2 = finVar p ε := by
      unfold finVar
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [mul_pow, Real.sq_sqrt (hp_nn x)]
    have hs2 : ∑ x, (Real.sqrt (p x) * (q x / p x - 1)) ^ 2 = finChi2 q p := by
      unfold finChi2
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [mul_pow, Real.sq_sqrt (hp_nn x)]
    rw [← hdiff, hs1, hs2] at hcs
    have hsr := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (finVar_nonneg hp_nn ε)] at hsr
    exact hsr
  have hess : finChi2 q p = (finRelESS q p)⁻¹ - 1 := by
    unfold finRelESS
    rw [inv_inv]
    exact finChi2_eq_sum_sq_div_sub_one hp0 hq1 hp1
  refine ⟨hbound, hess, ?_⟩
  dsimp only
  let εs : α → ℝ := fun x => q x / p x - 1
  have hmean : finMean p εs = 0 := by
    unfold finMean; dsimp only [εs]
    have hterm : ∀ x, p x * (q x / p x - 1) = q x - p x := fun x => by
      field_simp [ne_of_gt (hp0 x)]
    simp_rw [hterm, Finset.sum_sub_distrib, hq1, hp1, sub_self]
  have hvar : finVar p εs = finChi2 q p := by
    unfold finVar finChi2; rw [hmean]
    refine Finset.sum_congr rfl fun x _ => by simp [εs]
  have hgap : finMean q εs - finMean p εs = finChi2 q p := by
    rw [hmean, sub_zero, finChi2_eq_sum_sq_div_sub_one hp0 hq1 hp1]
    unfold finMean; dsimp only [εs]
    have hterm : ∀ x, q x * (q x / p x - 1) = q x ^ 2 / p x - q x := fun x => by ring
    simp_rw [hterm, Finset.sum_sub_distrib, hq1]
  refine ⟨hmean, hvar, ?_⟩
  rw [hgap, hvar, Real.mul_self_sqrt hchi2_nn]

/-- **Theorem 2e (General `L^s` / Rényi-`r` Hölder bound)**:
For any conjugate exponents `r, s > 1` (`1/r + 1/s = 1`), every proxy error `ε : α → ℝ` and
tilted distribution `q` obey:
`|E_q[ε]| ≤ (E_p[|ε|^s])^(1/s) * exp((1/s) * D_r(q ‖ p))`. -/
theorem renyi_lq_goodhart_rescue {α : Type*} [Fintype α] {q p ε : α → ℝ} {r s : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hr : 1 < r) (hs : 1 < s) (hconj : 1 / r + 1 / s = 1) :
    |finMean q ε|
      ≤ (∑ x, p x * |ε x| ^ s) ^ (1 / s) * Real.exp ((1 / s) * finRenyi r q p) := by
  have hholder_conj : r.HolderConjugate s :=
    (Real.holderConjugate_iff).mpr ⟨hr, by simpa [one_div] using hconj⟩
  have h1r : 0 < 1 / r := one_div_pos.mpr (by linarith)
  have h1s : 0 < 1 / s := one_div_pos.mpr (by linarith)
  have hp_nn : ∀ x, 0 ≤ p x := fun x => le_of_lt (hp0 x)
  -- Express |E_q[ε]| ≤ ∑ x, (p(x)^(1/r) * (q(x)/p(x))) * (p(x)^(1/s) * |ε x|)
  have habs_le : |finMean q ε|
      ≤ ∑ x, (p x ^ (1 / r) * (q x / p x)) * (p x ^ (1 / s) * |ε x|) := by
    unfold finMean
    calc |∑ x, q x * ε x|
        ≤ ∑ x, |q x * ε x| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ x, (p x ^ (1 / r) * (q x / p x)) * (p x ^ (1 / s) * |ε x|) := by
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [abs_mul, abs_of_nonneg (hq0 x)]
          have hpow : p x ^ (1 / r) * p x ^ (1 / s) = p x := by
            rw [← Real.rpow_add (hp0 x), hconj, Real.rpow_one]
          have hpx : p x ≠ 0 := ne_of_gt (hp0 x)
          calc q x * |ε x| = p x * (q x / p x) * |ε x| := by field_simp [hpx]
            _ = (p x ^ (1 / r) * p x ^ (1 / s)) * (q x / p x) * |ε x| := by rw [hpow]
            _ = (p x ^ (1 / r) * (q x / p x)) * (p x ^ (1 / s) * |ε x|) := by ring
  have hholder := Real.inner_le_Lp_mul_Lq (Finset.univ : Finset α)
    (fun x => p x ^ (1 / r) * (q x / p x))
    (fun x => p x ^ (1 / s) * |ε x|) hholder_conj
  have hterm_r : ∀ x, |p x ^ (1 / r) * (q x / p x)| ^ r = p x * (q x / p x) ^ r := by
    intro x
    have hnn : 0 ≤ p x ^ (1 / r) * (q x / p x) :=
      mul_nonneg (Real.rpow_nonneg (hp_nn x) _) (div_nonneg (hq0 x) (hp_nn x))
    rw [abs_of_nonneg hnn, Real.mul_rpow (Real.rpow_nonneg (hp_nn x) _) (div_nonneg (hq0 x) (hp_nn x)),
      ← Real.rpow_mul (hp_nn x), one_div_mul_cancel (by linarith), Real.rpow_one]
  have hterm_s : ∀ x, abs (p x ^ (1 / s) * |ε x|) ^ s = p x * |ε x| ^ s := by
    intro x
    have hnn : 0 ≤ p x ^ (1 / s) * |ε x| := mul_nonneg (Real.rpow_nonneg (hp_nn x) _) (abs_nonneg _)
    rw [abs_of_nonneg hnn, Real.mul_rpow (Real.rpow_nonneg (hp_nn x) _) (abs_nonneg _),
      ← Real.rpow_mul (hp_nn x), one_div_mul_cancel (by linarith), Real.rpow_one]
  simp_rw [hterm_r, hterm_s] at hholder
  -- Identify (∑ p * (q/p)^r)^(1/r) = exp((1/s) * D_r(q ‖ p))
  have hsum_r_pos : 0 < ∑ x, p x * (q x / p x) ^ r := by
    have hne : ∃ x : α, 0 < q x := by
      by_contra hall; push Not at hall
      have hzero : ∀ x, q x = 0 := fun x => le_antisymm (hall x) (hq0 x)
      linarith [Finset.sum_eq_zero (s := Finset.univ) fun x _ => hzero x]
    obtain ⟨x₀, hx₀⟩ := hne
    exact Finset.sum_pos'
      (fun x _ => mul_nonneg (hp_nn x) (Real.rpow_nonneg (div_nonneg (hq0 x) (hp_nn x)) _))
      ⟨x₀, Finset.mem_univ _, mul_pos (hp0 x₀) (Real.rpow_pos_of_pos (div_pos hx₀ (hp0 x₀)) _)⟩
  have hrenyi_exp : (∑ x, p x * (q x / p x) ^ r) ^ (1 / r)
      = Real.exp ((1 / s) * finRenyi r q p) := by
    unfold finRenyi
    have hexp_eq : (1 / s) * ((1 / (r - 1)) * Real.log (∑ x, p x * (q x / p x) ^ r))
        = (1 / r) * Real.log (∑ x, p x * (q x / p x) ^ r) := by
      have hcoef : (1 / s) * (1 / (r - 1)) = 1 / r := by
        have h1s_eq : 1 / s = 1 - 1 / r := by linarith
        rw [h1s_eq]
        field_simp [show r ≠ 0 by linarith, show r - 1 ≠ 0 by linarith]
      rw [← mul_assoc, hcoef]
    rw [hexp_eq, mul_comm, ← Real.rpow_def_of_pos hsum_r_pos]
  calc |finMean q ε|
      ≤ ∑ x, (p x ^ (1 / r) * (q x / p x)) * (p x ^ (1 / s) * |ε x|) := habs_le
    _ ≤ (∑ x, p x * (q x / p x) ^ r) ^ (1 / r) * (∑ x, p x * |ε x| ^ s) ^ (1 / s) := hholder
    _ = (∑ x, p x * |ε x| ^ s) ^ (1 / s) * Real.exp ((1 / s) * finRenyi r q p) := by
        rw [hrenyi_exp, mul_comm]

/-- **Theorem 2f (Two-point KL-versus-variance separation; "catastrophic Goodhart" in the weak
sense used here)**.
For EVERY KL budget `B > 0`, variance scale `σ > 0` and target `M > 0` there exist a 2-state
probability space `(p, q)` on `Bool` and an error `ε` with:
- `E_p[ε] = 0` and `Var_p(ε) = σ²`,
- `KL(q ‖ p) ≤ B`,
- yet `E_q[ε] ≥ M`,
- and `E_q[ε] = σ * √(χ²(q ‖ p))`.

Scope. `(p, q, ε)` are chosen after `(B, σ, M)`: the base law `p` has a rare state of mass
`exp(-T)` with `T` growing with `B, M`, and `ε` is a two-point error with variance `σ²`. It shows
that no function of `KL` alone can bound `E_q[ε]` over error laws of fixed variance, which is
consistent with the `χ²` bound `chi2_ess_goodhart_rescue`. It is NOT the statement of Kwa, Thomas,
Garriga-Alonso (2024), "Catastrophic Goodhart: regularizing RLHF with KL divergence does not
mitigate heavy-tailed reward misspecification" (arXiv:2407.14503), which fixes a heavy-tailed
error distribution, takes the policy class to be all policies, and shows that KL can go to 0 while
the true utility stays at its baseline (proxy utility unbounded). No heavy-tail notion is
formalized here. -/
theorem kl_two_point_variance_separation {B σ M : ℝ} (hB : 0 < B) (hσ : 0 < σ) (hM : 0 < M) :
    ∃ (p q ε : Bool → ℝ),
      (∀ b, 0 < p b) ∧ (∀ b, 0 < q b) ∧ (∑ b, p b = 1) ∧ (∑ b, q b = 1)
      ∧ finMean p ε = 0 ∧ finVar p ε = σ ^ 2
      ∧ finKL q p ≤ B
      ∧ M ≤ finMean q ε
      ∧ finMean q ε = σ * Real.sqrt (finChi2 q p) := by
  -- Choose T large enough that q₁ = B / (2 T) ≤ 1/4, p₁ = exp(-T) ≤ q₁/2,
  -- KL(q ‖ p) ≤ B, and σ * (q₁ - p₁) / √(p₁(1 - p₁)) ≥ M!
  let T : ℝ := max (max 4 (2 * B)) (max (64 * M / (σ * B) + 4) (8 / B))
  have hT4 : 4 ≤ T := le_trans (le_max_left _ _) (le_max_left _ _)
  have hT2B : 2 * B ≤ T := le_trans (le_max_right _ _) (le_max_left _ _)
  have hTM : 64 * M / (σ * B) + 4 ≤ T := le_trans (le_max_left _ _) (le_max_right _ _)
  have hT_invB : 8 / B ≤ T := le_trans (le_max_right _ _) (le_max_right _ _)
  have hT_pos : 0 < T := by linarith
  let p₁ : ℝ := Real.exp (-T)
  let q₁ : ℝ := B / (2 * T)
  have hp₁_pos : 0 < p₁ := Real.exp_pos _
  have hq₁_pos : 0 < q₁ := div_pos hB (by linarith)
  have hq₁_le_quarter : q₁ ≤ 1 / 4 := by
    dsimp only [q₁]
    rw [div_le_div_iff₀ (by linarith) (by norm_num : (0 : ℝ) < 4)]
    linarith
  have hq₁_lt1 : q₁ < 1 := by linarith
  have hexp_T_half : T ^ 2 / 8 ≤ Real.exp (T / 2) := by
    have h := Real.sum_le_exp_of_nonneg (show 0 ≤ T / 2 by linarith) 3
    simp [Finset.sum_range_succ, Nat.factorial] at h
    nlinarith
  have hexp_T : T ^ 2 / 2 ≤ Real.exp T := by
    have h := Real.sum_le_exp_of_nonneg (show 0 ≤ T by linarith) 3
    simp [Finset.sum_range_succ, Nat.factorial] at h
    nlinarith
  have hp₁_le_half_q₁ : p₁ ≤ q₁ / 2 := by
    dsimp only [p₁, q₁]
    have hBT : 8 ≤ B * T := by
      have := (div_le_iff₀ hB).mp hT_invB
      linarith
    have h4T : 4 * T ≤ B * Real.exp T := by
      have h1 : B * (T ^ 2 / 2) ≤ B * Real.exp T := mul_le_mul_of_nonneg_left hexp_T (le_of_lt hB)
      nlinarith
    rw [Real.exp_neg]
    have : (Real.exp T)⁻¹ ≤ B / (4 * T) := by
      rw [le_div_iff₀ (by linarith), inv_mul_le_iff₀ (Real.exp_pos T)]
      linarith
    linarith [show B / (2 * T) / 2 = B / (4 * T) by ring]
  have hp₁_lt_half : p₁ < 1 / 2 := by linarith
  have hp₁_lt1 : p₁ < 1 := by linarith
  have hp₁_le_q₁ : p₁ ≤ q₁ := by linarith
  -- Construct p = bernPMF p₁, q = bernPMF q₁, ε = σ * (centered unit-variance witness)
  let p : Bool → ℝ := bernPMF p₁
  let q : Bool → ℝ := bernPMF q₁
  let ε : Bool → ℝ := fun b =>
    if b then σ * Real.sqrt ((1 - p₁) / p₁) else -σ * Real.sqrt (p₁ / (1 - p₁))
  have hp_pos : ∀ b, 0 < p b := bernPMF_pos hp₁_pos hp₁_lt1
  have hq_pos : ∀ b, 0 < q b := bernPMF_pos hq₁_pos hq₁_lt1
  have hp_sum : ∑ b, p b = 1 := bernPMF_sum p₁
  have hq_sum : ∑ b, q b = 1 := bernPMF_sum q₁
  have h1mp₁ : 0 < 1 - p₁ := by linarith
  have hmean : finMean p ε = 0 := by
    unfold finMean; dsimp only [p, ε, bernPMF]
    simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true]
    have h1 : p₁ * (σ * Real.sqrt ((1 - p₁) / p₁)) = σ * Real.sqrt (p₁ * (1 - p₁)) := by
      rw [Real.sqrt_div (le_of_lt h1mp₁), Real.sqrt_mul (le_of_lt hp₁_pos)]
      have hsp : Real.sqrt p₁ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp₁_pos)
      have hsq : Real.sqrt p₁ * Real.sqrt p₁ = p₁ := Real.mul_self_sqrt (le_of_lt hp₁_pos)
      field_simp [hsp]; nlinarith [hsq]
    have h2 : (1 - p₁) * (-σ * Real.sqrt (p₁ / (1 - p₁))) = -(σ * Real.sqrt (p₁ * (1 - p₁))) := by
      rw [Real.sqrt_div (le_of_lt hp₁_pos), Real.sqrt_mul (le_of_lt hp₁_pos)]
      have hs1 : Real.sqrt (1 - p₁) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr h1mp₁)
      have hsq : Real.sqrt (1 - p₁) * Real.sqrt (1 - p₁) = 1 - p₁ := Real.mul_self_sqrt (le_of_lt h1mp₁)
      field_simp [hs1]; nlinarith [hsq]
    linarith
  have hvar : finVar p ε = σ ^ 2 := by
    unfold finVar; rw [hmean]; dsimp only [p, ε, bernPMF]
    simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true, sub_zero]
    rw [mul_pow, Real.sq_sqrt (div_nonneg (le_of_lt h1mp₁) (le_of_lt hp₁_pos)),
      mul_pow, neg_sq, Real.sq_sqrt (div_nonneg (le_of_lt hp₁_pos) (le_of_lt h1mp₁))]
    field_simp [ne_of_gt hp₁_pos, ne_of_gt h1mp₁]
    ring
  -- KL(q ‖ p) = q₁ ln(q₁/p₁) + (1 - q₁) ln((1 - q₁)/(1 - p₁)) ≤ q₁ * T + 0 = B / 2 ≤ B!
  have hkl_le : finKL q p ≤ B := by
    change finKL (bernPMF q₁) (bernPMF p₁) ≤ B
    rw [finKL_bern]
    unfold binKL
    have hlog1 : Real.log (q₁ / p₁) ≤ T := by
      rw [Real.log_div (ne_of_gt hq₁_pos) (ne_of_gt hp₁_pos)]
      have hq_log : Real.log q₁ ≤ 0 := Real.log_nonpos (le_of_lt hq₁_pos) (le_of_lt hq₁_lt1)
      have hp_log : Real.log p₁ = -T := Real.log_exp (-T)
      linarith
    have hlog2 : Real.log ((1 - q₁) / (1 - p₁)) ≤ 0 := by
      apply Real.log_nonpos (div_nonneg (sub_nonneg.mpr (le_of_lt hq₁_lt1)) (le_of_lt h1mp₁))
      exact (div_le_one h1mp₁).mpr (sub_le_sub_left hp₁_le_q₁ 1)
    have ht1 : q₁ * Real.log (q₁ / p₁) ≤ q₁ * T :=
      mul_le_mul_of_nonneg_left hlog1 (le_of_lt hq₁_pos)
    have ht2 : (1 - q₁) * Real.log ((1 - q₁) / (1 - p₁)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (le_of_lt hq₁_lt1)) hlog2
    have hqT : q₁ * T = B / 2 := by dsimp only [q₁]; field_simp [ne_of_gt hT_pos]
    linarith
  -- Compute exact E_q[ε] = σ * (q₁ - p₁) / √(p₁ (1 - p₁)) = σ * √(χ²(q ‖ p))
  have hgap_eq : finMean q ε = σ * (q₁ - p₁) / Real.sqrt (p₁ * (1 - p₁)) := by
    unfold finMean; dsimp only [q, ε, bernPMF]
    simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true]
    rw [Real.sqrt_div (le_of_lt h1mp₁), Real.sqrt_div (le_of_lt hp₁_pos),
      Real.sqrt_mul (le_of_lt hp₁_pos)]
    have hsp : Real.sqrt p₁ ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp₁_pos)
    have hs1 : Real.sqrt (1 - p₁) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr h1mp₁)
    have hsqp : Real.sqrt p₁ * Real.sqrt p₁ = p₁ := Real.mul_self_sqrt (le_of_lt hp₁_pos)
    have hsq1 : Real.sqrt (1 - p₁) * Real.sqrt (1 - p₁) = 1 - p₁ := Real.mul_self_sqrt (le_of_lt h1mp₁)
    field_simp [hsp, hs1]
    nlinarith [hsqp, hsq1]
  have hchi2_eq : finChi2 q p = (q₁ - p₁) ^ 2 / (p₁ * (1 - p₁)) := by
    unfold finChi2; dsimp only [q, p, bernPMF]
    simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true]
    field_simp [ne_of_gt hp₁_pos, ne_of_gt h1mp₁]
    ring
  have hgap_chi2 : finMean q ε = σ * Real.sqrt (finChi2 q p) := by
    rw [hgap_eq, hchi2_eq, Real.sqrt_div (sq_nonneg _), Real.sqrt_sq (by linarith)]
    ring
  -- Show M ≤ finMean q ε
  have hgap_ge_M : M ≤ finMean q ε := by
    rw [hgap_eq]
    have hden_le : Real.sqrt (p₁ * (1 - p₁)) ≤ Real.exp (-T / 2) := by
      have hle : p₁ * (1 - p₁) ≤ p₁ :=
        mul_le_of_le_one_right (le_of_lt hp₁_pos) (sub_le_self 1 (le_of_lt hp₁_pos))
      have hsr : Real.sqrt (p₁ * (1 - p₁)) ≤ Real.sqrt p₁ := Real.sqrt_le_sqrt hle
      have hsr_p : Real.sqrt p₁ = Real.exp (-T / 2) := by
        dsimp only [p₁]
        rw [Real.sqrt_eq_iff_eq_sq (le_of_lt (Real.exp_pos _)) (le_of_lt (Real.exp_pos _)),
          sq, ← Real.exp_add]
        congr 1; ring
      linarith
    have hnum_ge : σ * (q₁ / 2) ≤ σ * (q₁ - p₁) :=
      mul_le_mul_of_nonneg_left (by linarith [hp₁_le_half_q₁]) (le_of_lt hσ)
    have hdiv_ge : σ * (q₁ / 2) / Real.exp (-T / 2) ≤ σ * (q₁ - p₁) / Real.sqrt (p₁ * (1 - p₁)) := by
      calc σ * (q₁ / 2) / Real.exp (-T / 2)
          ≤ σ * (q₁ - p₁) / Real.exp (-T / 2) :=
            div_le_div_of_nonneg_right hnum_ge (le_of_lt (Real.exp_pos _))
        _ ≤ σ * (q₁ - p₁) / Real.sqrt (p₁ * (1 - p₁)) :=
            div_le_div_of_nonneg_left (mul_nonneg (le_of_lt hσ) (sub_nonneg.mpr hp₁_le_q₁))
              (Real.sqrt_pos.mpr (mul_pos hp₁_pos h1mp₁)) hden_le
    have hrew : σ * (q₁ / 2) / Real.exp (-T / 2) = σ * (q₁ / 2) * Real.exp (T / 2) := by
      rw [show -T / 2 = -(T / 2) by ring, Real.exp_neg, div_inv_eq_mul]
    have hge_lin : σ * B * T / 32 ≤ σ * (q₁ / 2) * Real.exp (T / 2) := by
      have h1 : σ * (q₁ / 2) * (T ^ 2 / 8) ≤ σ * (q₁ / 2) * Real.exp (T / 2) :=
        mul_le_mul_of_nonneg_left hexp_T_half
          (mul_nonneg (le_of_lt hσ) (div_nonneg (le_of_lt hq₁_pos) zero_le_two))
      have h2 : σ * (q₁ / 2) * (T ^ 2 / 8) = σ * B * T / 32 := by
        dsimp only [q₁]; field_simp [ne_of_gt hT_pos]; ring
      linarith
    have hM_le : M ≤ σ * B * T / 32 := by
      have hσB : 0 < σ * B := mul_pos hσ hB
      have h1 : 64 * M / (σ * B) ≤ T := by linarith
      have h2 := (div_le_iff₀ hσB).mp h1
      linarith
    linarith
  exact ⟨p, q, ε, hp_pos, hq_pos, hp_sum, hq_sum, hmean, hvar, hkl_le, hgap_ge_M, hgap_chi2⟩

/-! ### Part 3: Non-Gaussian Finite-Space Goodhart Phase-Transition Theorem -/

/-- **Theorem 3 (Non-Gaussian finite-space Goodhart phase-transition theorem)**:
On any finite space `(α, p)` with positive base distribution `p`, proxy `g`, and true utility `u`:
Suppose:
1. Proxy is positively correlated with true utility at baseline: `Cov_p(u, g) > 0`,
2. The proxy-maximizing slice `M_g = {x : g x = g_max}` has lower conditional true utility than
   baseline: `E_p[u | M_g] < E_p[u]`.
Then along the exact Gibbs tilting curve `β ↦ P_β`:
- (a) `E_{P_β}[u] → E_p[u | M_g]` as `β → +∞`,
- (b) there exists a collapse threshold `β_coll > 0` such that `E_{P_β}[u] < E_p[u]` for ALL
  `β ≥ β_coll`,
- (c) there exists an interior global maximizer `β* ∈ (0, β_coll)` of `β ↦ E_{P_β}[u]` over
  `[0, ∞)` satisfying `E_{P_{β*}}[u] > E_p[u]` and exact zero-covariance stationarity
  `Cov_{P_{β*}}(u, g) = 0`. -/
theorem goodhart_phase_transition {α : Type*} [Fintype α] [Nonempty α]
    {p g u : α → ℝ} (hp0 : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (hcov0 : 0 < finCov p u g)
    (htrap :
      let gmax := Finset.univ.sup' Finset.univ_nonempty g
      let M := Finset.univ.filter (fun x => g x = gmax)
      (∑ x ∈ M, p x * u x) / (∑ x ∈ M, p x) < finMean p u) :
    let gmax := Finset.univ.sup' Finset.univ_nonempty g
    let M := Finset.univ.filter (fun x => g x = gmax)
    let u_lim := (∑ x ∈ M, p x * u x) / (∑ x ∈ M, p x)
    Filter.Tendsto (fun β => finMean (gibbsTilt p g β) u) Filter.atTop (nhds u_lim)
      ∧ (∃ β_coll > 0, ∀ β ≥ β_coll, finMean (gibbsTilt p g β) u < finMean p u)
      ∧ (∃ β_star > 0,
          (∀ β ≥ 0, finMean (gibbsTilt p g β) u ≤ finMean (gibbsTilt p g β_star) u)
          ∧ finMean p u < finMean (gibbsTilt p g β_star) u
          ∧ finCov (gibbsTilt p g β_star) u g = 0) := by
  intro gmax M u_lim
  classical
  have hle_max : ∀ x : α, g x ≤ gmax := fun x => Finset.le_sup' g (Finset.mem_univ x)
  have hM_nonempty : M.Nonempty := by
    obtain ⟨x₀, _, hx₀⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty g
    exact ⟨x₀, Finset.mem_filter.mpr ⟨Finset.mem_univ x₀, hx₀.symm⟩⟩
  have hM_mass_pos : 0 < ∑ x ∈ M, p x :=
    Finset.sum_pos (fun x _ => hp0 x) hM_nonempty
  -- (a) Prove E_{P_β}[u] → u_lim as β → +∞ by shifting exponents by -β * gmax
  have htendsto : Filter.Tendsto (fun β => finMean (gibbsTilt p g β) u) Filter.atTop (nhds u_lim) := by
    have hrew : ∀ β : ℝ, finMean (gibbsTilt p g β) u
        = (∑ x, p x * u x * Real.exp (β * (g x - gmax)))
          / (∑ x, p x * Real.exp (β * (g x - gmax))) := by
      intro β
      unfold finMean gibbsTilt finMGF
      have hexp_pos : Real.exp (β * gmax) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hnum : ∑ x, p x * Real.exp (β * g x) * u x
          = Real.exp (β * gmax) * ∑ x, p x * u x * Real.exp (β * (g x - gmax)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        have : Real.exp (β * gmax) * Real.exp (β * (g x - gmax)) = Real.exp (β * g x) := by
          rw [← Real.exp_add]; congr 1; ring
        calc p x * Real.exp (β * g x) * u x
            = p x * (Real.exp (β * gmax) * Real.exp (β * (g x - gmax))) * u x := by rw [this]
          _ = Real.exp (β * gmax) * (p x * u x * Real.exp (β * (g x - gmax))) := by ring
      have hden : ∑ x, p x * Real.exp (β * g x)
          = Real.exp (β * gmax) * ∑ x, p x * Real.exp (β * (g x - gmax)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        have : Real.exp (β * gmax) * Real.exp (β * (g x - gmax)) = Real.exp (β * g x) := by
          rw [← Real.exp_add]; congr 1; ring
        calc p x * Real.exp (β * g x)
            = p x * (Real.exp (β * gmax) * Real.exp (β * (g x - gmax))) := by rw [this]
          _ = Real.exp (β * gmax) * (p x * Real.exp (β * (g x - gmax))) := by ring
      have hterm_eq : ∑ x, p x * Real.exp (β * g x) / (∑ y, p y * Real.exp (β * g y)) * u x
          = (∑ x, p x * Real.exp (β * g x) * u x) / (∑ y, p y * Real.exp (β * g y)) := by
        rw [Finset.sum_div]; refine Finset.sum_congr rfl fun x _ => by ring
      rw [hterm_eq, hnum, hden, mul_div_mul_left _ _ hexp_pos]
    have hfun_eq : (fun β => finMean (gibbsTilt p g β) u)
        = fun β => (∑ x, p x * u x * Real.exp (β * (g x - gmax)))
                    / (∑ x, p x * Real.exp (β * (g x - gmax))) := funext hrew
    rw [hfun_eq]
    have hlim_exp : ∀ x : α, Filter.Tendsto (fun β => Real.exp (β * (g x - gmax))) Filter.atTop
        (nhds (if x ∈ M then (1 : ℝ) else 0)) := by
      intro x
      by_cases hxM : x ∈ M
      · have hgx : g x = gmax := (Finset.mem_filter.mp hxM).2
        simp only [hxM, ↓reduceIte, hgx, sub_self, mul_zero, Real.exp_zero]
        exact tendsto_const_nhds
      · have hgx_lt : g x < gmax := lt_of_le_of_ne (hle_max x) (fun h => hxM (Finset.mem_filter.mpr ⟨Finset.mem_univ x, h⟩))
        simp only [hxM, ↓reduceIte]
        have hneg : g x - gmax < 0 := sub_neg.mpr hgx_lt
        have hmul : Filter.Tendsto (fun β => β * (g x - gmax)) Filter.atTop Filter.atBot :=
          Filter.Tendsto.atTop_mul_const_of_neg hneg Filter.tendsto_id
        exact Real.tendsto_exp_atBot.comp hmul
    have hnum_lim : Filter.Tendsto
        (fun β => ∑ x, p x * u x * Real.exp (β * (g x - gmax)))
        Filter.atTop (nhds (∑ x ∈ M, p x * u x)) := by
      have h1 : Filter.Tendsto
          (fun β => ∑ x, p x * u x * Real.exp (β * (g x - gmax)))
          Filter.atTop (nhds (∑ x : α, p x * u x * (if x ∈ M then (1 : ℝ) else 0))) :=
        tendsto_finsetSum _ fun x _ => (hlim_exp x).const_mul (p x * u x)
      convert h1 using 2
      symm
      calc ∑ x : α, p x * u x * (if x ∈ M then (1 : ℝ) else 0)
          = ∑ x : α, if x ∈ M then p x * u x else 0 :=
            Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
        _ = ∑ x ∈ M, p x * u x := by simp [Finset.sum_ite_mem]
    have hden_lim : Filter.Tendsto
        (fun β => ∑ x, p x * Real.exp (β * (g x - gmax)))
        Filter.atTop (nhds (∑ x ∈ M, p x)) := by
      have h1 : Filter.Tendsto
          (fun β => ∑ x, p x * Real.exp (β * (g x - gmax)))
          Filter.atTop (nhds (∑ x : α, p x * (if x ∈ M then (1 : ℝ) else 0))) :=
        tendsto_finsetSum _ fun x _ => (hlim_exp x).const_mul (p x)
      convert h1 using 2
      symm
      calc ∑ x : α, p x * (if x ∈ M then (1 : ℝ) else 0)
          = ∑ x : α, if x ∈ M then p x else 0 :=
            Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
        _ = ∑ x ∈ M, p x := by simp [Finset.sum_ite_mem]
    exact hnum_lim.div hden_lim (ne_of_gt hM_mass_pos)
  -- (b) Collapse threshold β_coll > 0
  have hcoll : ∃ β_coll > 0, ∀ β ≥ β_coll, finMean (gibbsTilt p g β) u < finMean p u := by
    have hev : ∀ᶠ β in Filter.atTop, finMean (gibbsTilt p g β) u < finMean p u :=
      htendsto.eventually (Iio_mem_nhds htrap)
    rw [Filter.eventually_atTop] at hev
    obtain ⟨B₀, hB₀⟩ := hev
    refine ⟨max B₀ 1, by positivity, fun β hβ => hB₀ β (le_trans (le_max_left _ _) hβ)⟩
  obtain ⟨β_coll, hβ_coll_pos, hβ_coll⟩ := hcoll
  -- (c) Existence of interior global maximizer β* ∈ (0, β_coll) with Cov = 0!
  let F : ℝ → ℝ := fun β => finMean (gibbsTilt p g β) u
  have hF_deriv : ∀ β : ℝ, HasDerivAt F (finCov (gibbsTilt p g β) u g) β :=
    fun β => (gibbs_fluctuation_dissipation hp0 hp1 β).2.1
  have hF_cont : Continuous F :=
    continuous_iff_continuousAt.mpr fun β => (hF_deriv β).continuousAt
  have hF0 : F 0 = finMean p u := by dsimp only [F]; rw [gibbsTilt_zero hp1]
  -- Initial strict gain: ∃ β₁ ∈ (0, β_coll) with F β₁ > F 0
  have hinit_gain : ∃ β₁ ∈ Set.Icc (0 : ℝ) β_coll, F 0 < F β₁ := by
    have hd0 : HasDerivAt F (finCov p u g) 0 := by
      have h := hF_deriv 0; rwa [gibbsTilt_zero hp1] at h
    have hslope := hd0.tendsto_slope_zero_right
    have hev1 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), 0 < t⁻¹ • (F (0 + t) - F 0) :=
      hslope.eventually (Ioi_mem_nhds hcov0)
    have hev2 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), t < β_coll :=
      eventually_nhdsWithin_of_eventually_nhds (Iio_mem_nhds hβ_coll_pos)
    have hev3 : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), (0 : ℝ) < t :=
      self_mem_nhdsWithin
    have : Filter.NeBot (nhdsWithin (0 : ℝ) (Set.Ioi 0)) := nhdsWithin_Ioi_neBot le_rfl
    obtain ⟨β₁, hpos_slope, hβ₁_lt, hβ₁_pos⟩ := (hev1.and (hev2.and hev3)).exists
    rw [zero_add, smul_eq_mul] at hpos_slope
    have hlt : F 0 < F β₁ := by
      have := mul_pos hβ₁_pos hpos_slope
      have hcancel : β₁ * (β₁⁻¹ * (F β₁ - F 0)) = F β₁ - F 0 := by field_simp [ne_of_gt hβ₁_pos]
      linarith
    exact ⟨β₁, ⟨le_of_lt hβ₁_pos, le_of_lt hβ₁_lt⟩, hlt⟩
  obtain ⟨β₁, hβ₁_mem, hβ₁_gt⟩ := hinit_gain
  -- Compactness on [0, β_coll] yields a maximizer β*
  obtain ⟨β_star, hβ_star_mem, hβ_star_max⟩ :=
    isCompact_Icc.exists_isMaxOn (Set.nonempty_Icc.mpr (le_of_lt hβ_coll_pos)) hF_cont.continuousOn
  have hgt0 : F 0 < F β_star := lt_of_lt_of_le hβ₁_gt (hβ_star_max hβ₁_mem)
  have hβ_star_pos : 0 < β_star := by
    rcases eq_or_lt_of_le hβ_star_mem.1 with h0 | hpos
    · exfalso; rw [← h0] at hgt0; exact lt_irrefl _ hgt0
    · exact hpos
  have hβ_star_lt : β_star < β_coll := by
    rcases eq_or_lt_of_le hβ_star_mem.2 with heq | hlt
    · exfalso
      have hlt0 : F β_coll < F 0 := by rw [hF0]; exact hβ_coll β_coll le_rfl
      rw [heq] at hgt0; linarith
    · exact hlt
  have hglobal_max : ∀ β ≥ 0, F β ≤ F β_star := by
    intro β hβ0
    rcases le_or_gt β β_coll with hle | hgt
    · exact hβ_star_max ⟨hβ0, hle⟩
    · have hlt : F β < F 0 := by rw [hF0]; exact hβ_coll β (le_of_lt hgt)
      linarith
  have hloc_max : IsLocalMax F β_star := by
    rw [IsLocalMax, IsMaxFilter]
    refine Filter.eventually_of_mem (Ioo_mem_nhds hβ_star_pos hβ_star_lt) fun β hβ => ?_
    exact hβ_star_max ⟨le_of_lt hβ.1, le_of_lt hβ.2⟩
  have hcov_zero : finCov (gibbsTilt p g β_star) u g = 0 :=
    hloc_max.hasDerivAt_eq_zero (hF_deriv β_star)
  exact ⟨htendsto, ⟨β_coll, hβ_coll_pos, hβ_coll⟩,
    ⟨β_star, hβ_star_pos, hglobal_max, by rwa [← hF0], hcov_zero⟩⟩

/-! ### Part 4: Multi-Proxy Consensus Goodhart Reduction & Echo-Chamber Floor -/

/-- **Theorem 4a (Multi-proxy convex consensus Goodhart certificate)**:
For `K` proxies with error functions `ε : Fin K → α → ℝ` and convex weights `w : Fin K → ℝ`
(`w_k ≥ 0`, `∑ w_k = 1`), the ensemble error `ε_bar(x) = ∑ k, w k * ε k x` satisfies:
1. `Var_p(ε_bar) = ∑ j, ∑ k, w j * w k * Cov_p(ε j, ε k)`,
2. `|E_q[ε_bar] - E_p[ε_bar]| ≤ √(∑ j, ∑ k, w j * w k * Cov_p(ε j, ε k)) * √(χ²(q ‖ p))`. -/
theorem consensus_goodhart_bound {α : Type*} [Fintype α] {K : ℕ}
    {q p : α → ℝ} {ε : Fin K → α → ℝ} {w : Fin K → ℝ}
    (hp0 : ∀ x, 0 < p x) (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1) :
    let εbar : α → ℝ := fun x => ∑ k : Fin K, w k * ε k x
    finVar p εbar = ∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k)
      ∧ |finMean q εbar - finMean p εbar|
          ≤ Real.sqrt (∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k))
            * Real.sqrt (finChi2 q p) := by
  intro εbar
  have hmean_bar : finMean p εbar = ∑ k : Fin K, w k * finMean p (ε k) := by
    unfold finMean; dsimp only [εbar]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    refine Finset.sum_congr rfl fun x _ => by ring
  have hvar_eq : finVar p εbar = ∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k) := by
    have hdiff : ∀ x, εbar x - finMean p εbar = ∑ k : Fin K, w k * (ε k x - finMean p (ε k)) := by
      intro x
      dsimp only [εbar]; rw [hmean_bar, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun k _ => by ring
    unfold finVar
    simp_rw [hdiff, sq, Finset.sum_mul, Finset.mul_sum]
    calc ∑ x : α, ∑ j : Fin K, ∑ k : Fin K,
            p x * (w j * (ε j x - finMean p (ε j)) * (w k * (ε k x - finMean p (ε k))))
        = ∑ j : Fin K, ∑ x : α, ∑ k : Fin K,
            p x * (w j * (ε j x - finMean p (ε j)) * (w k * (ε k x - finMean p (ε k)))) :=
          Finset.sum_comm
      _ = ∑ j : Fin K, ∑ k : Fin K, ∑ x : α,
            p x * (w j * (ε j x - finMean p (ε j)) * (w k * (ε k x - finMean p (ε k)))) := by
          refine Finset.sum_congr rfl fun j _ => Finset.sum_comm
      _ = ∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k) := by
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
          unfold finCov; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => by ring
  have hrescue := (chi2_ess_goodhart_rescue hp0 hq1 hp1).1 εbar
  rw [hvar_eq] at hrescue
  exact ⟨hvar_eq, hrescue⟩

/-- **Theorem 4b (Equicorrelated consensus optimality & irreducible echo-chamber floor)**:
For `K ≥ 1` equicorrelated proxies (`Var_p(ε_k) = σ²`, `Cov_p(ε_j, ε_k) = ρ σ²` for `j ≠ k`)
and any weights `w` summing to `1`:
1. Exact variance decomposition:
   `Var_p(∑ w_k ε_k) = σ² * (ρ + (1 - ρ) * ∑ w_k²)`,
2. When `ρ ≤ 1`, `V ≥ σ² * (ρ + (1 - ρ) / K)` (attained by uniform weights, and only by them when
   `ρ < 1`, `σ ≠ 0`; see `equicorrelated_uniform_unique`),
3. **Echo-chamber floor:** When `0 ≤ ρ ≤ 1`, EVERY ensemble weighting obeys
   `Var_p(∑ w_k ε_k) ≥ ρ * σ²` (no matter how large `K` is). -/
theorem equicorrelated_consensus_floor {α : Type*} [Fintype α] {K : ℕ} (hK : 0 < K)
    {p : α → ℝ} {ε : Fin K → α → ℝ} {w : Fin K → ℝ} {σ ρ : ℝ}
    (hw1 : ∑ k : Fin K, w k = 1)
    (hvar_eq : ∀ k : Fin K, finVar p (ε k) = σ ^ 2)
    (hcov_eq : ∀ j k : Fin K, j ≠ k → finCov p (ε j) (ε k) = ρ * σ ^ 2) :
    let V := ∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k)
    V = σ ^ 2 * (ρ + (1 - ρ) * ∑ k : Fin K, w k ^ 2)
      ∧ (ρ ≤ 1 → σ ^ 2 * (ρ + (1 - ρ) / (K : ℝ)) ≤ V)
      ∧ (0 ≤ ρ → ρ ≤ 1 → ρ * σ ^ 2 ≤ V) := by
  intro V
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hV_eq : V = σ ^ 2 * (ρ + (1 - ρ) * ∑ k : Fin K, w k ^ 2) := by
    dsimp only [V]
    have hcov_all : ∀ j k : Fin K, finCov p (ε j) (ε k)
        = ρ * σ ^ 2 + (if j = k then (1 - ρ) * σ ^ 2 else 0) := by
      intro j k
      by_cases hjk : j = k
      · subst hjk; rw [finCov_self, hvar_eq j]; simp; ring
      · rw [hcov_eq j k hjk]; simp [hjk]
    simp_rw [hcov_all, mul_add, Finset.sum_add_distrib]
    have h1 : ∑ j : Fin K, ∑ k : Fin K, w j * w k * (ρ * σ ^ 2) = ρ * σ ^ 2 := by
      have : ∀ j, ∑ k : Fin K, w j * w k * (ρ * σ ^ 2) = w j * (ρ * σ ^ 2) * ∑ k : Fin K, w k := by
        intro j; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => by ring
      simp_rw [this, hw1, mul_one, ← Finset.sum_mul, hw1, one_mul]
    have h2 : ∑ j : Fin K, ∑ k : Fin K, w j * w k * (if j = k then (1 - ρ) * σ ^ 2 else 0)
        = (1 - ρ) * σ ^ 2 * ∑ k : Fin K, w k ^ 2 := by
      have hinner : ∀ j : Fin K,
          ∑ k : Fin K, w j * w k * (if j = k then (1 - ρ) * σ ^ 2 else 0)
            = (1 - ρ) * σ ^ 2 * w j ^ 2 := by
        intro j
        rw [Finset.sum_eq_single j]
        · simp; ring
        · intro k _ hkj; simp [Ne.symm hkj]
        · intro h; exact absurd (Finset.mem_univ j) h
      simp_rw [hinner, ← Finset.mul_sum]
    rw [h1, h2]; ring
  have hsum_sq_ge : 1 / (K : ℝ) ≤ ∑ k : Fin K, w k ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) (fun _ => (1 : ℝ)) w
    simp [hw1] at hcs
    exact (div_le_iff₀ hK_pos).mpr (by linarith)
  refine ⟨hV_eq, fun hρ1 => ?_, fun hρ0 hρ1 => ?_⟩
  · rw [hV_eq]
    have h1m : 0 ≤ 1 - ρ := by linarith
    have hmul : (1 - ρ) * (1 / (K : ℝ)) ≤ (1 - ρ) * ∑ k : Fin K, w k ^ 2 :=
      mul_le_mul_of_nonneg_left hsum_sq_ge h1m
    have hdiv : (1 - ρ) * (1 / (K : ℝ)) = (1 - ρ) / (K : ℝ) := by ring
    exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg σ)
  · rw [hV_eq]
    have hnn : 0 ≤ (1 - ρ) * ∑ k : Fin K, w k ^ 2 :=
      mul_nonneg (by linarith) (Finset.sum_nonneg fun k _ => sq_nonneg _)
    nlinarith [sq_nonneg σ]

/-- Uniform weights are the unique minimizers in the equicorrelated model: for `ρ < 1`, `σ ≠ 0`,
weights `w` with `∑ w = 1` attain the variance `σ² (ρ + (1 - ρ)/K)` iff `w k = 1/K` for all `k`. -/
theorem equicorrelated_uniform_unique {α : Type*} [Fintype α] {K : ℕ} (hK : 0 < K)
    {p : α → ℝ} {ε : Fin K → α → ℝ} {w : Fin K → ℝ} {σ ρ : ℝ}
    (hw1 : ∑ k : Fin K, w k = 1)
    (hvar_eq : ∀ k : Fin K, finVar p (ε k) = σ ^ 2)
    (hcov_eq : ∀ j k : Fin K, j ≠ k → finCov p (ε j) (ε k) = ρ * σ ^ 2)
    (hρ : ρ < 1) (hσ : σ ≠ 0) :
    (∑ j : Fin K, ∑ k : Fin K, w j * w k * finCov p (ε j) (ε k)
        = σ ^ 2 * (ρ + (1 - ρ) / (K : ℝ)))
      ↔ ∀ k, w k = 1 / (K : ℝ) := by
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  obtain ⟨hV, -, -⟩ := equicorrelated_consensus_floor hK hw1 hvar_eq hcov_eq
  have hexp : ∑ k : Fin K, (w k - 1 / (K : ℝ)) ^ 2 = ∑ k : Fin K, w k ^ 2 - 1 / (K : ℝ) := by
    have hterm : ∀ k : Fin K, (w k - 1 / (K : ℝ)) ^ 2
        = w k ^ 2 - (2 / (K : ℝ)) * w k + 1 / (K : ℝ) ^ 2 := fun k => by ring
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hw1]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  have hpos : 0 < σ ^ 2 * (1 - ρ) := mul_pos (by positivity) (by linarith)
  rw [hV]
  constructor
  · intro h
    have h1 : σ ^ 2 * (1 - ρ) * (∑ k : Fin K, w k ^ 2 - 1 / (K : ℝ)) = 0 := by
      field_simp at h ⊢
      nlinarith [h]
    have h2 : ∑ k : Fin K, (w k - 1 / (K : ℝ)) ^ 2 = 0 := by
      rw [hexp]
      rcases mul_eq_zero.mp h1 with h | h
      · exact absurd h (ne_of_gt hpos)
      · exact h
    intro k
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (w i - 1 / (K : ℝ)))).mp h2 k
      (Finset.mem_univ k)
    have := pow_eq_zero_iff (two_ne_zero) |>.mp this
    linarith
  · intro h
    have h2 : ∑ k : Fin K, (w k - 1 / (K : ℝ)) ^ 2 = 0 :=
      Finset.sum_eq_zero fun k _ => by rw [h k]; ring
    rw [hexp] at h2
    have : ∑ k : Fin K, w k ^ 2 = 1 / (K : ℝ) := by linarith
    rw [this]
    ring

/-! ### Part 5: CVaR / Top-α Selection Duality & Escape-Resilience Bridge -/

/-- **Theorem 5a (KL & χ² bounds for `α`-bounded tilts with simultaneous attainment)**:
For any tail level `a ∈ (0, 1]` and any `a`-bounded tilt `q` (`q x ≤ a⁻¹ * p x` for all `x`):
1. `KL(q ‖ p) ≤ ln(1 / a)`,
2. `χ²(q ‖ p) ≤ 1 / a - 1`,
3. **Exact simultaneous attainment:** On any event `E : Finset α` with mass `∑_{x ∈ E} p x = a`,
   the conditional distribution `q_E(x) = (if x ∈ E then p x / a else 0)` satisfies
   `q_E ≤ a⁻¹ p`, `KL(q_E ‖ p) = ln(1 / a)`, AND `χ²(q_E ‖ p) = 1 / a - 1`. -/
theorem cvar_top_alpha_div_bounds {α : Type*} [Fintype α] [DecidableEq α] {q p : α → ℝ} {a : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1)
    (ha0 : 0 < a) (hbound : ∀ x, q x ≤ p x / a) :
    finKL q p ≤ Real.log (1 / a)
      ∧ finChi2 q p ≤ 1 / a - 1
      ∧ ∀ E : Finset α, ∑ x ∈ E, p x = a →
          let qE : α → ℝ := fun x => if x ∈ E then p x / a else 0
          (∀ x, 0 ≤ qE x) ∧ (∑ x, qE x = 1) ∧ (∀ x, qE x ≤ p x / a)
            ∧ finKL qE p = Real.log (1 / a) ∧ finChi2 qE p = 1 / a - 1 := by
  have hkl : finKL q p ≤ Real.log (1 / a) := by
    unfold finKL
    calc ∑ x, q x * Real.log (q x / p x)
        ≤ ∑ x, q x * Real.log (1 / a) := by
          refine Finset.sum_le_sum fun x _ => ?_
          by_cases hqx : q x = 0
          · simp [hqx]
          · have hqx_pos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqx)
            have hrat : q x / p x ≤ 1 / a := by
              rw [div_le_div_iff₀ (hp0 x) ha0, one_mul]
              exact (le_div_iff₀ ha0).mp (hbound x)
            exact mul_le_mul_of_nonneg_left
              (Real.log_le_log (div_pos hqx_pos (hp0 x)) hrat) (le_of_lt hqx_pos)
      _ = Real.log (1 / a) := by rw [← Finset.sum_mul, hq1, one_mul]
  have hchi2 : finChi2 q p ≤ 1 / a - 1 := by
    rw [finChi2_eq_sum_sq_div_sub_one hp0 hq1 hp1]
    have hsum : ∑ x, q x ^ 2 / p x ≤ 1 / a := by
      calc ∑ x, q x ^ 2 / p x
          ≤ ∑ x, q x * (1 / a) := by
            refine Finset.sum_le_sum fun x _ => ?_
            have hrat : q x / p x ≤ 1 / a := by
              rw [div_le_div_iff₀ (hp0 x) ha0, one_mul]
              exact (le_div_iff₀ ha0).mp (hbound x)
            calc q x ^ 2 / p x = q x * (q x / p x) := by ring
              _ ≤ q x * (1 / a) := mul_le_mul_of_nonneg_left hrat (hq0 x)
        _ = 1 / a := by rw [← Finset.sum_mul, hq1, one_mul]
    linarith
  refine ⟨hkl, hchi2, fun E hE => ?_⟩
  dsimp only
  let qE : α → ℝ := fun x => if x ∈ E then p x / a else 0
  have hqE0 : ∀ x, 0 ≤ qE x := fun x => by
    dsimp only [qE]; split_ifs
    · exact div_nonneg (le_of_lt (hp0 x)) (le_of_lt ha0)
    · exact le_rfl
  have hqE1 : ∑ x, qE x = 1 := by
    dsimp only [qE]
    rw [← Finset.sum_filter]
    have hfilt : Finset.univ.filter (fun x => x ∈ E) = E := by ext x; simp
    rw [hfilt, ← Finset.sum_div, hE, div_self (ne_of_gt ha0)]
  have hqEb : ∀ x, qE x ≤ p x / a := fun x => by
    dsimp only [qE]; split_ifs
    · exact le_rfl
    · exact div_nonneg (le_of_lt (hp0 x)) (le_of_lt ha0)
  have hqE_kl : finKL qE p = Real.log (1 / a) := by
    unfold finKL; dsimp only [qE]
    have hterm : ∀ x, (if x ∈ E then p x / a else 0) * Real.log ((if x ∈ E then p x / a else 0) / p x)
        = (if x ∈ E then p x / a else 0) * Real.log (1 / a) := by
      intro x; split_ifs
      · congr 2; field_simp [ne_of_gt (hp0 x), ne_of_gt ha0]
      · simp
    simp_rw [hterm, ← Finset.sum_mul]
    have hsum_eq : ∑ x, (if x ∈ E then p x / a else 0) = 1 := hqE1
    rw [hsum_eq, one_mul]
  have hqE_chi2 : finChi2 qE p = 1 / a - 1 := by
    rw [finChi2_eq_sum_sq_div_sub_one hp0 hqE1 hp1]
    dsimp only [qE]
    have hterm : ∀ x, (if x ∈ E then p x / a else 0) ^ 2 / p x
        = if x ∈ E then p x / a ^ 2 else 0 := by
      intro x; split_ifs
      · field_simp [ne_of_gt (hp0 x), ne_of_gt ha0]
      · simp
    simp_rw [hterm, ← Finset.sum_filter]
    have hfilt : Finset.univ.filter (fun x => x ∈ E) = E := by ext x; simp
    rw [hfilt, ← Finset.sum_div, hE]
    field_simp [ne_of_gt ha0]
  exact ⟨hqE0, hqE1, hqEb, hqE_kl, hqE_chi2⟩

/-- **Theorem 5b (CVaR / Top-`α` Goodhart bounds & Rockafellar–Uryasev–Chernoff ceiling)**:
For any `a ∈ (0, 1]` and any `a`-bounded tilt `q` (`q x ≤ p x / a` for all `x`):
1. Heavy-tailed finite-variance Goodhart bound: `|E_q[ε] - E_p[ε]| ≤ √(Var_p(ε)) * √(1/a - 1)`,
2. Sub-Gaussian Goodhart bound (logarithmic in `1/a`): `|E_q[ε] - E_p[ε]| ≤ σ * √(2 ln(1/a))`,
3. Rockafellar–Uryasev / Chernoff free-energy ceiling for any loss `L` and `β > 0`:
   `E_q[L] ≤ (Λ_L(β) + ln(1/a)) / β`. -/
theorem cvar_goodhart_and_chernoff {α : Type*} [Fintype α] {q p ε L : α → ℝ} {a σ β : ℝ}
    (hq0 : ∀ x, 0 ≤ q x) (hp0 : ∀ x, 0 < p x)
    (hq1 : ∑ x, q x = 1) (hp1 : ∑ x, p x = 1)
    (ha0 : 0 < a) (hbound : ∀ x, q x ≤ p x / a)
    (hσ : 0 ≤ σ) (hβ : 0 < β)
    (hsg_pos : ∀ l : ℝ, 0 < l → finCGF p (fun x => ε x - finMean p ε) l ≤ (1 / 2) * σ ^ 2 * l ^ 2)
    (hsg_neg : ∀ l : ℝ, 0 < l → finCGF p (fun x => -(ε x - finMean p ε)) l ≤ (1 / 2) * σ ^ 2 * l ^ 2) :
    |finMean q ε - finMean p ε| ≤ Real.sqrt (finVar p ε) * Real.sqrt (1 / a - 1)
      ∧ |finMean q ε - finMean p ε| ≤ σ * Real.sqrt (2 * Real.log (1 / a))
      ∧ finMean q L ≤ (finCGF p L β + Real.log (1 / a)) / β := by
  have hdiv := by
    classical
    exact cvar_top_alpha_div_bounds hq0 hp0 hq1 hp1 ha0 hbound
  have h1 : |finMean q ε - finMean p ε| ≤ Real.sqrt (finVar p ε) * Real.sqrt (1 / a - 1) := by
    calc |finMean q ε - finMean p ε|
        ≤ Real.sqrt (finVar p ε) * Real.sqrt (finChi2 q p) :=
          (chi2_ess_goodhart_rescue hp0 hq1 hp1).1 ε
      _ ≤ Real.sqrt (finVar p ε) * Real.sqrt (1 / a - 1) :=
          mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hdiv.2.1) (Real.sqrt_nonneg _)
  have h2 : |finMean q ε - finMean p ε| ≤ σ * Real.sqrt (2 * Real.log (1 / a)) := by
    calc |finMean q ε - finMean p ε|
        ≤ σ * Real.sqrt (2 * finKL q p) :=
          subgaussian_goodhart_gap hq0 hp0 hq1 hp1 hσ hsg_pos hsg_neg
      _ ≤ σ * Real.sqrt (2 * Real.log (1 / a)) :=
          mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith [hdiv.1])) hσ
  have h3 : finMean q L ≤ (finCGF p L β + Real.log (1 / a)) / β := by
    calc finMean q L
        ≤ (finCGF p L β + finKL q p) / β := donsker_varadhan_bound hq0 hp0 hq1 hp1 hβ
      _ ≤ (finCGF p L β + Real.log (1 / a)) / β :=
          div_le_div_of_nonneg_right (by linarith [hdiv.1]) (le_of_lt hβ)
  exact ⟨h1, h2, h3⟩

end Solved.Stats.Goodhart
