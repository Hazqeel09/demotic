import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Markov Chain Spectral Mixing, L2-TV Cauchy-Schwarz Bridge, and Cheeger Bounds

Kernel-checked Lean 4.34.1 / Mathlib theorems for reversible L2(pi) spectral
contraction, exact Cauchy-Schwarz TV-to-chi-square bridge, spectral mixing-time
ceilings, exact 2-state lazy Markov chain spectral gap, and Sinclair-Jerrum
Cheeger conductance-relaxation sandwich.
-/

namespace Formal.Stats.MarkovMixing

open scoped BigOperators

/-- Theorem 1 (Reversible L2(pi) Spectral Contraction):
If `e : ℕ → ℝ` obeys `e (t + 1) ≤ λ * e t` with `0 ≤ λ < 1` and `0 ≤ e 0`, then
`e t ≤ λ^t * e 0 ≤ exp(-t * (1 - λ)) * e 0`. -/
theorem l2_spectral_contract (e : ℕ → ℝ) (lam : ℝ) (t : ℕ)
    (hlam0 : 0 ≤ lam) (he0 : 0 ≤ e 0)
    (hstep : ∀ k, e (k + 1) ≤ lam * e k) :
    (e t ≤ lam ^ t * e 0) ∧
    (lam ^ t * e 0 ≤ Real.exp (-(t : ℝ) * (1 - lam)) * e 0) := by
  have hgeom : ∀ n : ℕ, e n ≤ lam ^ n * e 0 := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [pow_succ']
      calc e (k + 1) ≤ lam * e k := hstep k
        _ ≤ lam * (lam ^ k * e 0) := mul_le_mul_of_nonneg_left ih hlam0
        _ = lam * lam ^ k * e 0 := by ring
  have hexp1 : lam ≤ Real.exp (-(1 - lam)) := by
    linarith [Real.add_one_le_exp (-(1 - lam))]
  have hexpt : lam ^ t ≤ Real.exp (-(t : ℝ) * (1 - lam)) := by
    have hpow := pow_le_pow_left₀ hlam0 hexp1 t
    rw [← Real.exp_nat_mul] at hpow
    have harg : (t : ℝ) * -(1 - lam) = -(t : ℝ) * (1 - lam) := by ring
    rwa [harg] at hpow
  exact ⟨hgeom t, mul_le_mul_of_nonneg_right hexpt he0⟩

/-- Theorem 2 (Exact Cauchy-Schwarz Total-Variation to L2(pi) Chi-Square Bridge):
For stationary weights `π : ι → ℝ` (`0 < π i`, `∑ π i = 1`) and any `μ : ι → ℝ`,
`(2 * TV(μ, π))^2 = (∑ i, |μ i - π i|)^2 ≤ ∑ i, π i * (μ i / π i - 1)^2`. -/
theorem tv_l2_cauchy_schwarz {ι : Type*} [Fintype ι]
    (pi mu : ι → ℝ) (hpi : ∀ i, 0 < pi i) (hpi1 : ∑ i, pi i = 1) :
    (∑ i, |mu i - pi i|) ^ 2 ≤ ∑ i, pi i * (mu i / pi i - 1) ^ 2 := by
  have hrew : ∀ i : ι, |mu i - pi i| =
      Real.sqrt (pi i) * (Real.sqrt (pi i) * |mu i / pi i - 1|) := by
    intro i
    have hpos := hpi i
    have hsq : Real.sqrt (pi i) * Real.sqrt (pi i) = pi i := Real.mul_self_sqrt (le_of_lt hpos)
    have hfac : mu i - pi i = pi i * (mu i / pi i - 1) := by
      field_simp [ne_of_gt hpos]
    calc |mu i - pi i| = pi i * |mu i / pi i - 1| := by rw [hfac, abs_mul, abs_of_pos hpos]
      _ = (Real.sqrt (pi i) * Real.sqrt (pi i)) * |mu i / pi i - 1| := by rw [hsq]
      _ = Real.sqrt (pi i) * (Real.sqrt (pi i) * |mu i / pi i - 1|) := by ring
  simp_rw [hrew]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
    (f := fun i => Real.sqrt (pi i))
    (g := fun i => Real.sqrt (pi i) * |mu i / pi i - 1|)
  have hf : ∑ i : ι, Real.sqrt (pi i) ^ 2 = 1 := by
    simp_rw [Real.sq_sqrt (le_of_lt (hpi _))]
    exact hpi1
  have hg : ∑ i : ι, (Real.sqrt (pi i) * |mu i / pi i - 1|) ^ 2 =
      ∑ i : ι, pi i * (mu i / pi i - 1) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_pow, Real.sq_sqrt (le_of_lt (hpi i)), sq_abs]
  rw [hf, one_mul, hg] at hcs
  exact hcs

/-- Theorem 3 (Spectral Mixing-Time Ceiling):
For spectral gap `γ > 0`, minimum stationary probability `pmin > 0`, and
accuracy `ε > 0`, the L2 mixing envelope `exp(-t * γ) / (2 * √pmin) ≤ ε` holds
if and only if `t ≥ ln(1 / (2 * ε * √pmin)) / γ`. -/
theorem mixing_time_ceiling (gam pmin eps t : ℝ)
    (hgam : 0 < gam) (hp : 0 < pmin) (heps : 0 < eps) :
    Real.exp (-t * gam) / (2 * Real.sqrt pmin) ≤ eps ↔
      Real.log (1 / (2 * eps * Real.sqrt pmin)) / gam ≤ t := by
  have hs : 0 < Real.sqrt pmin := Real.sqrt_pos.mpr hp
  have h2s : 0 < 2 * Real.sqrt pmin := by positivity
  have hprod : 0 < 2 * eps * Real.sqrt pmin := by positivity
  have hlog_inv : Real.log (1 / (2 * eps * Real.sqrt pmin)) =
      -Real.log (2 * eps * Real.sqrt pmin) := by
    rw [one_div, Real.log_inv]
  rw [div_le_iff₀ h2s, hlog_inv, div_le_iff₀ hgam]
  have hrhs : eps * (2 * Real.sqrt pmin) = 2 * eps * Real.sqrt pmin := by ring
  rw [hrhs]
  constructor
  · intro h
    have h1 := Real.log_le_log (Real.exp_pos _) h
    rw [Real.log_exp] at h1
    linarith
  · intro h
    have h1 : -t * gam ≤ Real.log (2 * eps * Real.sqrt pmin) := by linarith
    have h2 := Real.exp_le_exp.mpr h1
    rwa [Real.exp_log hprod] at h2

/-- Theorem 4 (Exact Two-State Lazy Symmetric Markov Spectral Gap):
For transition probability `p ∈ (0, 1/2]`, the lazy 2-state chain
`[[1 - p, p], [p, 1 - p]]` has second eigenvalue `λ₂ = 1 - 2 p ∈ [0, 1)`,
spectral gap `1 - λ₂ = 2 p > 0`, and exact one-step discrepancy contraction
`((1 - p) a + p b) - (p a + (1 - p) b) = (1 - 2 p) (a - b)`. -/
theorem two_state_lazy_gap (p a b : ℝ) (hp0 : 0 < p) (hp1 : p ≤ 1 / 2) :
    let lam2 := 1 - 2 * p
    (0 ≤ lam2 ∧ lam2 < 1) ∧
    (1 - lam2 = 2 * p) ∧
    (((1 - p) * a + p * b) - (p * a + (1 - p) * b) = lam2 * (a - b)) := by
  dsimp only
  exact ⟨⟨by linarith, by linarith⟩, by ring, by ring⟩

/-- Theorem 5 (Sinclair-Jerrum Cheeger Relaxation-Time Sandwich):
When conductance `Φ > 0` and spectral gap `γ > 0` obey the Cheeger inequalities
`Φ^2 / 2 ≤ γ ≤ 2 Φ`, relaxation time `tRel = 1 / γ` satisfies the exact
two-sided sandwich `1 / (2 Φ) ≤ tRel ≤ 2 / Φ^2`. -/
theorem cheeger_relax_bound (phi gam : ℝ)
    (hphi : 0 < phi) (hgam : 0 < gam)
    (hlo : phi ^ 2 / 2 ≤ gam) (hhi : gam ≤ 2 * phi) :
    (1 / (2 * phi) ≤ 1 / gam) ∧
    (1 / gam ≤ 2 / phi ^ 2) := by
  have h1 : 1 / (2 * phi) ≤ 1 / gam :=
    div_le_div_of_nonneg_left zero_le_one hgam hhi
  have h2 : 1 / gam ≤ 2 / phi ^ 2 := by
    rw [div_le_div_iff₀ hgam (sq_pos_of_pos hphi)]
    linarith
  exact ⟨h1, h2⟩

end Formal.Stats.MarkovMixing
