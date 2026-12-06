import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Common Random Numbers, Antithetic Variates, Seat-Swapping, and Stratification

Kernel-checked Lean 4.34.1 / Mathlib theorems for paired-seed CRN variance
reduction and speedup, antithetic-variate variance drop, exact seat-swapped
first-player bias cancellation, Law-of-Total-Variance stratified reduction, and
RNG stream desynchronization variance jump.
-/

namespace Formal.Stats.CRNVariance

open scoped BigOperators

/-- Theorem 1 (Common Random Numbers Paired Variance and Equal-Variance Speedup):
For `σX, σY > 0` and `ρ ∈ [-1, 1]`, paired difference variance
`v_crn = σX^2 + σY^2 - 2 ρ σX σY` is nonnegative, strictly beats independent
variance `σX^2 + σY^2` iff `0 < ρ`, and yields exact `1 / (1 - ρ)` speedup
when `σX = σY` and `ρ < 1`. -/
theorem crn_paired_variance (sigX sigY rho : ℝ)
    (hX : 0 < sigX) (hY : 0 < sigY) (hr1 : rho ≤ 1) :
    let vInd := sigX ^ 2 + sigY ^ 2
    let vCrn := sigX ^ 2 + sigY ^ 2 - 2 * rho * sigX * sigY
    (0 ≤ vCrn) ∧
    (vCrn < vInd ↔ 0 < rho) ∧
    (sigX = sigY → rho < 1 → vInd / vCrn = 1 / (1 - rho)) := by
  dsimp only
  have hprod : 0 < sigX * sigY := mul_pos hX hY
  have hnn : 0 ≤ sigX ^ 2 + sigY ^ 2 - 2 * rho * sigX * sigY := by
    have hsq : 0 ≤ (sigX - sigY) ^ 2 := sq_nonneg _
    nlinarith
  have hiff : sigX ^ 2 + sigY ^ 2 - 2 * rho * sigX * sigY < sigX ^ 2 + sigY ^ 2 ↔ 0 < rho := by
    constructor
    · intro h
      have hpos : 0 < 2 * rho * sigX * sigY := by linarith
      nlinarith
    · intro hr
      nlinarith
  have hspeed : sigX = sigY → rho < 1 →
      (sigX ^ 2 + sigY ^ 2) / (sigX ^ 2 + sigY ^ 2 - 2 * rho * sigX * sigY) = 1 / (1 - rho) := by
    intro heq hlt1
    subst heq
    have hs2 : 0 < sigX ^ 2 := sq_pos_of_pos hX
    have h1mr : 0 < 1 - rho := by linarith
    have hnum : sigX ^ 2 + sigX ^ 2 = 2 * sigX ^ 2 := by ring
    have hden : sigX ^ 2 + sigX ^ 2 - 2 * rho * sigX * sigX = 2 * sigX ^ 2 * (1 - rho) := by ring
    rw [hden, hnum]
    field_simp [ne_of_gt hs2, ne_of_gt h1mr]
  exact ⟨hnn, hiff, hspeed⟩

/-- Theorem 2 (Antithetic Variates Variance Reduction):
For equal-variance antithetic draws (`σ > 0`, `ρ ∈ [-1, 1]`),
`Var((X + Y)/2) = (1 + ρ) σ^2 / 2` is nonnegative, strictly beats independent
averaging `σ^2 / 2` iff `ρ < 0`, and achieves exact zero variance at `ρ = -1`. -/
theorem antithetic_var_drop (sig rho : ℝ) (hs : 0 < sig) (hr0 : -1 ≤ rho) :
    (0 ≤ (1 + rho) * sig ^ 2 / 2) ∧
    ((1 + rho) * sig ^ 2 / 2 < sig ^ 2 / 2 ↔ rho < 0) ∧
    ((1 + (-1 : ℝ)) * sig ^ 2 / 2 = 0) := by
  have hs2 : 0 < sig ^ 2 := sq_pos_of_pos hs
  refine ⟨by nlinarith, ?_, by ring⟩
  constructor
  · intro h
    nlinarith
  · intro h
    nlinarith

/-- Theorem 3 (Exact Seat-Swapped First-Player Bias Cancellation):
Averaging mirrored seat assignments `(μA + b) - (μB - b)` and
`(μA - b) - (μB + b)` cancels arbitrary first-player bias `b` identically,
and averaging `μ + b` with `μ - b` recovers `μ` identically. -/
theorem seat_swap_unbiased (mu muA muB b : ℝ) :
    (((mu + b) + (mu - b)) / 2 = mu) ∧
    ((((muA + b) - (muB - b)) + ((muA - b) - (muB + b))) / 2 = muA - muB) := by
  exact ⟨by ring, by ring⟩

/-- Theorem 4 (Stratified Law-of-Total-Variance Reduction):
For stratum weights `w : ι → ℝ` (`0 ≤ w i`, `∑ w i = 1`), stratum means `μ`
with grand mean `μBar = ∑ w i * μ i`, and within-stratum variances `v`, total
variance splits into within-stratum plus between-stratum variance, proving
stratified variance `∑ w i * v i` never exceeds unstratified total variance. -/
theorem stratified_var_drop {ι : Type*} [Fintype ι]
    (w mu v : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    let muBar := ∑ i, w i * mu i
    (∑ i, w i * (v i + (mu i - muBar) ^ 2) =
      (∑ i, w i * v i) + ∑ i, w i * (mu i - muBar) ^ 2) ∧
    (∑ i, w i * v i ≤ ∑ i, w i * (v i + (mu i - muBar) ^ 2)) := by
  dsimp only
  set muBar := ∑ i, w i * mu i
  have hsplit : ∑ i, w i * (v i + (mu i - muBar) ^ 2) =
      (∑ i, w i * v i) + ∑ i, w i * (mu i - muBar) ^ 2 := by
    simp_rw [mul_add, Finset.sum_add_distrib]
  have hnn : 0 ≤ ∑ i, w i * (mu i - muBar) ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))
  exact ⟨hsplit, by linarith⟩

/-- Theorem 5 (RNG Desynchronization Variance Jump):
Dropping seed correlation from `ρSync` to `ρDesync < ρSync` (`σX, σY > 0`)
strictly inflates paired difference variance by exact jump
`2 * (ρSync - ρDesync) * σX * σY > 0`. -/
theorem rng_desync_penalty (sigX sigY rhoSync rhoDesync : ℝ)
    (hX : 0 < sigX) (hY : 0 < sigY) (hdrop : rhoDesync < rhoSync) :
    let vSync := sigX ^ 2 + sigY ^ 2 - 2 * rhoSync * sigX * sigY
    let vDesync := sigX ^ 2 + sigY ^ 2 - 2 * rhoDesync * sigX * sigY
    (vDesync - vSync = 2 * (rhoSync - rhoDesync) * sigX * sigY) ∧
    (vSync < vDesync) := by
  dsimp only
  have hdiff : (sigX ^ 2 + sigY ^ 2 - 2 * rhoDesync * sigX * sigY) -
      (sigX ^ 2 + sigY ^ 2 - 2 * rhoSync * sigX * sigY) =
      2 * (rhoSync - rhoDesync) * sigX * sigY := by ring
  have hpos : 0 < 2 * (rhoSync - rhoDesync) * sigX * sigY := by
    have : 0 < rhoSync - rhoDesync := by linarith
    positivity
  exact ⟨hdiff, by linarith⟩

end Formal.Stats.CRNVariance
