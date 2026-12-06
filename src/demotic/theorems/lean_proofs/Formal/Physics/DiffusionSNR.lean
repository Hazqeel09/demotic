import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic
import Mathlib.Probability.Independence.Integration
import Mathlib.MeasureTheory.Function.L2Space

/-!
# Diffusion Log-SNR Schedules, Tweedie Score Identity, Gaussian-Channel Wiener Risk, and Discretization Optimality

Six theorems for Gaussian diffusion schedules and the scalar additive-noise channel (the I-MMSE theorem is not among them):
1. `vp_ve_log_snr_monotone`: Variance-preserving signal schedule `α ∈ (0, 1)` maps strictly
   monotonically to `SNR(α) = α / (1 - α)` and bijectively via `logSNR(α) = ln(α / (1 - α))`
   onto `ℝ` with exact logistic inverse `σ(λ) = 1 / (1 + e^{-λ})`.
2. `tweedie_gaussian_score`: Exact Tweedie score-to-posterior-mean identity for any finite
   Gaussian mixture `p_σ(x) = ∑_i w_i exp(-(x - μ_i)^2 / (2 σ^2))`.
3. `gaussian_mmse_snr_bound`: Linear Gaussian Wiener MMSE `v / (1 + v s)` obeys the
   bounds `0 < mmse < min(v, 1 / s)` and strict anti-monotonicity in SNR `s`.
4. `gaussian_channel_linear_mmse` (risk of linear estimators in `Y = gX + N`, computed from the
   channel, minimum `v/(1+g^2 v)`) and `gaussian_rate_deriv_half_wiener` (derivative of the
   Gaussian-input rate formula `(1/2) ln(1+v s)`). The general I-MMSE theorem is NOT formalized.
5. `schedule_discretize_err`: Quadratic log-SNR schedule discretization error obeys
   `∑_k Δ_k^2 = Λ^2 / K + ∑_k (Δ_k - Λ / K)^2 ≥ Λ^2 / K`, uniquely minimized at uniform log-SNR.
-/

namespace Formal.Physics.DiffusionSNR

open scoped BigOperators
open MeasureTheory ProbabilityTheory

/-- **Theorem 1 (VP Schedule Log-SNR Monotonicity and Logistic Bijection).**
For `α ∈ (0, 1)`, `SNR(α) = α / (1 - α)` and `logSNR(α) = ln(α / (1 - α))` are strictly
increasing, and `σ(l) = 1 / (1 + exp(-l))` is the exact two-sided inverse of `logSNR`. -/
theorem vp_ve_log_snr_monotone {α₁ α₂ l : ℝ}
    (h10 : 0 < α₁) (h12 : α₁ < α₂) (h21 : α₂ < 1) :
    let snr : ℝ → ℝ := fun a => a / (1 - a)
    let logSnr : ℝ → ℝ := fun a => Real.log (a / (1 - a))
    let sig : ℝ → ℝ := fun x => 1 / (1 + Real.exp (-x))
    0 < snr α₁ ∧ snr α₁ < snr α₂ ∧ logSnr α₁ < logSnr α₂ ∧
      sig (logSnr α₁) = α₁ ∧ logSnr (sig l) = l := by
  intro snr logSnr sig
  have h1m1 : 0 < 1 - α₁ := by linarith
  have h1m2 : 0 < 1 - α₂ := by linarith
  have hα₂0 : 0 < α₂ := by linarith
  have hsnr1 : 0 < snr α₁ := div_pos h10 h1m1
  have hsnr_lt : snr α₁ < snr α₂ := by
    dsimp [snr]
    rw [div_lt_div_iff₀ h1m1 h1m2]
    nlinarith
  have hlog_lt : logSnr α₁ < logSnr α₂ := Real.log_lt_log hsnr1 hsnr_lt
  have hsig_log : sig (logSnr α₁) = α₁ := by
    dsimp [sig, logSnr]
    have hq : 0 < α₁ / (1 - α₁) := div_pos h10 h1m1
    rw [Real.exp_neg, Real.exp_log hq]
    field_simp [ne_of_gt h10, ne_of_gt h1m1]
    ring
  have hlog_sig : logSnr (sig l) = l := by
    dsimp [logSnr, sig]
    have hexp : 0 < Real.exp (-l) := Real.exp_pos (-l)
    have hden : 0 < 1 + Real.exp (-l) := by linarith
    have hquot : (1 / (1 + Real.exp (-l))) / (1 - 1 / (1 + Real.exp (-l))) = Real.exp l := by
      have h1 : 1 - 1 / (1 + Real.exp (-l)) = Real.exp (-l) / (1 + Real.exp (-l)) := by
        field_simp [ne_of_gt hden]; ring
      rw [h1, div_div_div_cancel_right₀ (ne_of_gt hden), Real.exp_neg]
      field_simp [ne_of_gt (Real.exp_pos l)]
    rw [hquot, Real.log_exp]
  exact ⟨hsnr1, hsnr_lt, hlog_lt, hsig_log, hlog_sig⟩

/-- **Theorem 2 (Exact Finite-Mixture Tweedie Score-to-Posterior-Mean Identity).**
For any `K ≥ 1` component Gaussian mixture with weights `w i > 0`, centers `μ i`, and
noise scale `σ > 0`, let `g i x = exp(-(x - μ i)^2 / (2 σ^2))` and `p(x) = ∑ i, w i * g i x`.
Then `p` is differentiable at every `x` with score
`p'(x) / p(x) = ((∑ i, q_i(x) * μ i) - x) / σ^2`, where `q_i(x) = w i * g i x / p(x)` sums to 1. -/
theorem tweedie_gaussian_score {K : ℕ} (hK : 0 < K) (w μ : Fin K → ℝ)
    (hw : ∀ i : Fin K, 0 < w i) {σ : ℝ} (hσ : 0 < σ) (x : ℝ) :
    let g : Fin K → ℝ → ℝ := fun i t => Real.exp (-((t - μ i) ^ 2) / (2 * σ ^ 2))
    let p : ℝ → ℝ := fun t => ∑ i : Fin K, w i * g i t
    let dp : ℝ := ∑ i : Fin K, w i * g i x * ((μ i - x) / σ ^ 2)
    let q : Fin K → ℝ := fun i => w i * g i x / p x
    0 < p x ∧
      (∑ i : Fin K, q i) = 1 ∧
      HasDerivAt p dp x ∧
      dp / p x = ((∑ i : Fin K, q i * μ i) - x) / σ ^ 2 := by
  intro g p dp q
  have hσ2 : 0 < σ ^ 2 := pow_pos hσ 2
  have hterm_pos : ∀ i : Fin K, 0 < w i * g i x := fun i => mul_pos (hw i) (Real.exp_pos _)
  have hp_pos : 0 < p x := by
    dsimp [p]
    have hne : (Finset.univ : Finset (Fin K)).Nonempty := ⟨⟨0, hK⟩, Finset.mem_univ _⟩
    exact Finset.sum_pos (fun i _ => hterm_pos i) hne
  have hp_ne : p x ≠ 0 := ne_of_gt hp_pos
  have hq_sum : (∑ i : Fin K, q i) = 1 := by
    dsimp [q]
    rw [← Finset.sum_div]
    exact div_self hp_ne
  have hderiv : HasDerivAt p dp x := by
    dsimp [p, dp]
    have h1 : ∀ i ∈ (Finset.univ : Finset (Fin K)),
        HasDerivAt (fun t => w i * g i t) (w i * g i x * ((μ i - x) / σ ^ 2)) x := by
      intro i _
      have hexp_arg : HasDerivAt (fun t => -((t - μ i) ^ 2) / (2 * σ ^ 2))
          ((μ i - x) / σ ^ 2) x := by
        have hsub : HasDerivAt (fun t => t - μ i) 1 x := (hasDerivAt_id x).sub_const (μ i)
        have hsq : HasDerivAt (fun t => (t - μ i) ^ 2) (2 * (x - μ i)) x := by
          have hm := hsub.fun_mul hsub
          have hfn : (fun t => (t - μ i) * (t - μ i)) = (fun t => (t - μ i) ^ 2) := by
            ext t; ring
          have hdval : 1 * (x - μ i) + (x - μ i) * 1 = 2 * (x - μ i) := by ring
          rwa [hfn, hdval] at hm
        have hneg : HasDerivAt (fun t => -((t - μ i) ^ 2)) (-(2 * (x - μ i))) x := hsq.neg
        have hdiv : HasDerivAt (fun t => -((t - μ i) ^ 2) / (2 * σ ^ 2))
            ((-(2 * (x - μ i))) / (2 * σ ^ 2)) x := hneg.div_const (2 * σ ^ 2)
        have hval : (-(2 * (x - μ i))) / (2 * σ ^ 2) = (μ i - x) / σ ^ 2 := by
          field_simp [ne_of_gt hσ2]; ring
        rwa [hval] at hdiv
      have hge : HasDerivAt (g i) (g i x * ((μ i - x) / σ ^ 2)) x := by
        dsimp [g]; exact hexp_arg.exp
      have hmul := hge.const_mul (w i)
      simpa [mul_assoc] using hmul
    exact HasDerivAt.fun_sum h1
  have htweedie : dp / p x = ((∑ i : Fin K, q i * μ i) - x) / σ ^ 2 := by
    have hdp_eq : dp = ((∑ i : Fin K, w i * g i x * μ i) - x * p x) / σ ^ 2 := by
      dsimp [dp, p]
      have hsplit : ∀ i : Fin K,
          w i * g i x * ((μ i - x) / σ ^ 2) =
            (w i * g i x * μ i - w i * g i x * x) / σ ^ 2 := by
        intro i; ring
      simp_rw [hsplit, ← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.sum_mul]
      ring
    have hq_mean : ∑ i : Fin K, q i * μ i = (∑ i : Fin K, w i * g i x * μ i) / p x := by
      dsimp [q]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hdp_eq, hq_mean]
    field_simp [hp_ne, ne_of_gt hσ2]
  exact ⟨hp_pos, hq_sum, hderiv, htweedie⟩

/-- **Theorem 3 (Gaussian Linear-Channel Wiener MMSE Bounds and Monotonicity).**
For signal variance `v > 0` and SNR `s > 0`, `mmse(v, s) = v / (1 + v s)` satisfies
`0 < mmse(v, s) < min(v, 1 / s)` and strict anti-monotonicity `s₁ < s₂ → mmse(v, s₂) < mmse(v, s₁)`. -/
theorem gaussian_mmse_snr_bound {v s₁ s₂ : ℝ} (hv : 0 < v) (hs1 : 0 < s₁) (hs12 : s₁ < s₂) :
    let mmse : ℝ → ℝ := fun s => v / (1 + v * s)
    0 < mmse s₁ ∧ mmse s₁ < v ∧ mmse s₁ < 1 / s₁ ∧ mmse s₂ < mmse s₁ := by
  intro mmse
  have hd1 : 0 < 1 + v * s₁ := by nlinarith
  have hd2 : 0 < 1 + v * s₂ := by nlinarith
  refine ⟨div_pos hv hd1, ?_, ?_, ?_⟩
  · dsimp [mmse]; rw [div_lt_iff₀ hd1]; nlinarith [mul_pos hv hs1]
  · dsimp [mmse]; rw [div_lt_div_iff₀ hd1 hs1]; nlinarith
  · dsimp [mmse]; rw [div_lt_div_iff₀ hd2 hd1]; nlinarith [mul_pos hv (sub_pos.mpr hs12)]

/-- **Theorem 4 (Scalar additive-noise channel (Gaussianity of `X`, `N` is not used): the Wiener value is the minimum quadratic risk of a
linear estimator, computed from the channel).**
Channel `Y = g X + N` on a probability space, `g : ℝ` (SNR `g^2`), input `X` and noise `N`
square-integrable and independent, `E N = 0`, `E X^2 = v > 0`, `E N^2 = 1`. For a linear
estimator `c Y` the risk is `risk c = E (X - c Y)^2 = (1 - c g)^2 v + c^2`; at `c* = g v / (1 + g^2 v)`
it equals `v / (1 + g^2 v)` (the `mmse v (g^2)` of Theorem 3) and `risk c* ≤ risk c` for all `c`.
Only *linear* estimators are covered: that this is the true MMSE `E (X - E[X | Y])^2` for a
Gaussian `X` is the classical jointly-Gaussian fact and is not formalized here. -/
theorem gaussian_channel_linear_mmse {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {X N : Ω → ℝ} (hX : MemLp X 2 μ) (hN : MemLp N 2 μ)
    (hind : IndepFun X N μ) (hN0 : μ[N] = 0) {v : ℝ} (hv : 0 < v)
    (hXv : μ[fun ω => X ω ^ 2] = v) (hNv : μ[fun ω => N ω ^ 2] = 1) (g : ℝ) :
    let risk : ℝ → ℝ := fun c => μ[fun ω => (X ω - c * (g * X ω + N ω)) ^ 2]
    let cstar : ℝ := g * v / (1 + g ^ 2 * v)
    (∀ c, risk c = (1 - c * g) ^ 2 * v + c ^ 2) ∧
      risk cstar = v / (1 + g ^ 2 * v) ∧ (∀ c, risk cstar ≤ risk c) := by
  intro risk cstar
  have hX2 := hX.integrable_sq
  have hN2 := hN.integrable_sq
  have hXN : Integrable (X * N) μ := hX.integrable_mul hN
  have hXNint : μ[X * N] = 0 := by
    rw [hind.integral_mul_eq_mul_integral hX.aestronglyMeasurable hN.aestronglyMeasurable, hN0,
      mul_zero]
  have hrisk : ∀ c, risk c = (1 - c * g) ^ 2 * v + c ^ 2 := by
    intro c
    have e : (fun ω => (X ω - c * (g * X ω + N ω)) ^ 2) = fun ω =>
        (1 - c * g) ^ 2 * X ω ^ 2 + (-2 * (1 - c * g) * c) * (X * N) ω + c ^ 2 * N ω ^ 2 := by
      funext ω; simp only [Pi.mul_apply]; ring
    show μ[fun ω => (X ω - c * (g * X ω + N ω)) ^ 2] = _
    have h1 : Integrable (fun ω => (1 - c * g) ^ 2 * X ω ^ 2) μ := hX2.const_mul _
    have h2 : Integrable (fun ω => (-2 * (1 - c * g) * c) * (X * N) ω) μ := hXN.const_mul _
    have h3 : Integrable (fun ω => c ^ 2 * N ω ^ 2) μ := hN2.const_mul _
    rw [e, integral_add (f := fun ω => (1 - c * g) ^ 2 * X ω ^ 2 + (-2 * (1 - c * g) * c) * (X * N) ω)
      (g := fun ω => c ^ 2 * N ω ^ 2) (h1.add h2) h3,
      integral_add (f := fun ω => (1 - c * g) ^ 2 * X ω ^ 2)
      (g := fun ω => (-2 * (1 - c * g) * c) * (X * N) ω) h1 h2,
      integral_const_mul, integral_const_mul, integral_const_mul]
    have hXv' : ∫ ω, X ω ^ 2 ∂μ = v := hXv
    have hNv' : ∫ ω, N ω ^ 2 ∂μ = 1 := hNv
    rw [hXv', hNv']
    have : μ[fun ω => (X * N) ω] = 0 := hXNint
    rw [this]; ring
  have hden : 0 < 1 + g ^ 2 * v := by positivity
  have hval : (1 - cstar * g) ^ 2 * v + cstar ^ 2 = v / (1 + g ^ 2 * v) := by
    dsimp [cstar]; field_simp; ring
  refine ⟨hrisk, by rw [hrisk]; exact hval, fun c => ?_⟩
  rw [hrisk, hrisk, hval]
  -- risk c - v/(1+g^2 v) = (1 + g^2 v) (c - c*)^2 ≥ 0
  have hid : (1 - c * g) ^ 2 * v + c ^ 2 - v / (1 + g ^ 2 * v) =
      (1 + g ^ 2 * v) * (c - cstar) ^ 2 := by
    dsimp [cstar]; field_simp; ring
  have : 0 ≤ (1 + g ^ 2 * v) * (c - cstar) ^ 2 := by positivity
  linarith

/-- **Theorem 4b (Derivative of the Gaussian-input rate formula equals half the Wiener MMSE).**
For `v > 0` and `s ≥ 0`, `d/dt [(1/2) log (1 + v t)] = (1/2) * (v / (1 + v s))` at `t = s`.
Here `(1/2) log (1 + v t)` is the *known value* of the mutual information of the Gaussian channel
with Gaussian input (Cover–Thomas, *Elements of Information Theory*, 2nd ed., Sec. 9.1); it is **not** derived from the channel in this file,
so together with Theorem 4 this is the Gaussian special case of the I-MMSE relation only up to
(i) that mutual-information formula and (ii) linear = conditional-mean MMSE for Gaussians.
The general I-MMSE theorem (Guo–Shamai–Verdú 2005) is not formalized. -/
theorem gaussian_rate_deriv_half_wiener {v s : ℝ} (hv : 0 < v) (hs : 0 ≤ s) :
    HasDerivAt (fun t => (1 / 2 : ℝ) * Real.log (1 + v * t))
      ((1 / 2 : ℝ) * (v / (1 + v * s))) s := by
  have hd : 1 + v * s ≠ 0 := ne_of_gt (by nlinarith)
  have hlin : HasDerivAt (fun t => 1 + v * t) v s := by
    have hm : HasDerivAt (fun t => v * t) v s := by
      simpa using (hasDerivAt_id s).const_mul v
    exact hm.const_add (1 : ℝ)
  have hlog : HasDerivAt (fun t => Real.log (1 + v * t)) (v / (1 + v * s)) s := hlin.log hd
  exact hlog.const_mul (1 / 2 : ℝ)

/-- **Theorem 5 (Log-SNR Discretization Quadratic Error Lower Floor and Uniform Optimality).**
For `K ≥ 1` schedule step sizes `Δ : Fin K → ℝ` spanning `Λ = ∑ k, Δ k`:
`∑ k, (Δ k)^2 = Λ^2 / K + ∑ k, (Δ k - Λ / K)^2 ≥ Λ^2 / K`,
with equality iff `Δ k = Λ / K` for every `k` (the last conjunct). -/
theorem schedule_discretize_err {K : ℕ} (hK : 0 < K) (Δ : Fin K → ℝ) :
    let Λ : ℝ := ∑ k : Fin K, Δ k
    let bar : ℝ := Λ / (K : ℝ)
    (∑ k : Fin K, (Δ k) ^ 2) = Λ ^ 2 / (K : ℝ) + ∑ k : Fin K, (Δ k - bar) ^ 2 ∧
      Λ ^ 2 / (K : ℝ) ≤ ∑ k : Fin K, (Δ k) ^ 2 ∧
      (∑ k : Fin K, (Δ k) ^ 2 = Λ ^ 2 / (K : ℝ) ↔ ∀ k : Fin K, Δ k = bar) := by
  intro Λ bar
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hKne : (K : ℝ) ≠ 0 := ne_of_gt hKpos
  have hid : (∑ k : Fin K, (Δ k) ^ 2) = Λ ^ 2 / (K : ℝ) + ∑ k : Fin K, (Δ k - bar) ^ 2 := by
    have hexp : ∑ k : Fin K, (Δ k - bar) ^ 2 =
        (∑ k : Fin K, (Δ k) ^ 2) - 2 * bar * (∑ k : Fin K, Δ k) +
          ∑ _k : Fin K, bar ^ 2 := by
      have h1 : ∀ k : Fin K, (Δ k - bar) ^ 2 = (Δ k) ^ 2 - 2 * bar * Δ k + bar ^ 2 := by
        intro k; ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hconst : ∑ _k : Fin K, bar ^ 2 = (K : ℝ) * bar ^ 2 := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hexp, hconst]
    change ∑ k : Fin K, (Δ k) ^ 2 =
      Λ ^ 2 / (K : ℝ) + ((∑ k : Fin K, (Δ k) ^ 2) - 2 * bar * Λ + (K : ℝ) * bar ^ 2)
    dsimp [bar]
    field_simp [hKne]
    ring
  have hnn : 0 ≤ ∑ k : Fin K, (Δ k - bar) ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  refine ⟨hid, by linarith, ?_⟩
  constructor
  · intro heq
    have hzero : ∑ k : Fin K, (Δ k - bar) ^ 2 = 0 := by linarith
    intro k
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg (Δ k - bar))).mp hzero k
      (Finset.mem_univ k)
    have h0 : Δ k - bar = 0 := by simpa using this
    linarith
  · intro hall
    have hz : ∑ k : Fin K, (Δ k - bar) ^ 2 = 0 :=
      Finset.sum_eq_zero fun k _ => by rw [hall k]; ring
    linarith

end Formal.Physics.DiffusionSNR
