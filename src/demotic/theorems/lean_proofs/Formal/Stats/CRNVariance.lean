import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Common random numbers, antithetic variates and stratification on finite probability spaces

Module `Formal.Stats.CRNVariance`, Lean 4.34.1 / Mathlib.

Genuine content (finite probability space `(Ω, p)`, `p ≥ 0`, `∑ p = 1`; expectation, covariance
and variance are defined from first principles as weighted sums):
* `variance_lin`, `variance_sub`: `Var(X - Y) = Var X + Var Y - 2 Cov(X, Y)`;
  `crn_variance_lt_iff`: the paired difference beats independent coupling iff `Cov > 0`;
  `cov_sq_le`: Cauchy-Schwarz, `Cov² ≤ Var X · Var Y`, with the attaining cases.
* `cov_nonpos_of_monotone_antitone`: weighted Chebyshev association inequality;
  `antithetic_variance_le`: for a monotone `f` on a linearly ordered finite space and an
  order-reversing, `p`-preserving involution `σ`, `Var((f + f∘σ)/2) ≤ Var f / 2`;
  attainment, a strict instance, and a non-monotone counterexample.
* `total_variance_decomposition`, `stratified_within_le`, `stratified_within_eq_iff`: law of
  total variance for a partition, and proportional stratification.
The scalar `(σ_X, σ_Y, ρ)` theorems at the end are elementary algebra, kept as corollaries.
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

/-! ### Finite probability spaces -/

section Finite

variable {Ω : Type*} [Fintype Ω]

/-- Expectation of `f` with respect to the weights `p` (a probability mass function when
`0 ≤ p` and `∑ p = 1`). -/
def expect (p f : Ω → ℝ) : ℝ := ∑ ω, p ω * f ω

/-- Covariance `E[(f - E f)(g - E g)]`. -/
def covariance (p f g : Ω → ℝ) : ℝ :=
  expect p (fun ω => (f ω - expect p f) * (g ω - expect p g))

/-- Variance `E[(f - E f)^2]`, defined as the covariance of `f` with itself. -/
def variance (p f : Ω → ℝ) : ℝ := covariance p f f

lemma expect_lin (p f g : Ω → ℝ) (c d : ℝ) :
    expect p (fun ω => c * f ω + d * g ω) = c * expect p f + d * expect p g := by
  unfold expect
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun ω _ => by ring)

lemma expect_const (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (c : ℝ) :
    expect p (fun _ => c) = c := by
  unfold expect
  rw [← Finset.sum_mul, hp1, one_mul]

lemma covariance_symm (p f g : Ω → ℝ) : covariance p f g = covariance p g f := by
  unfold covariance expect
  exact Finset.sum_congr rfl (fun ω _ => by ring)

/-- Computational form `Cov(f,g) = E[fg] - E f · E g` (needs `∑ p = 1`). -/
lemma covariance_eq (p f g : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) :
    covariance p f g = expect p (fun ω => f ω * g ω) - expect p f * expect p g := by
  unfold covariance
  have h : ∀ a b : ℝ, expect p (fun ω => (f ω - a) * (g ω - b)) =
      expect p (fun ω => f ω * g ω) - b * expect p f - a * expect p g + a * b := by
    intro a b
    unfold expect
    have hp : ∑ ω, p ω * (a * b) = a * b := by rw [← Finset.sum_mul, hp1, one_mul]
    have : ∀ ω, p ω * ((f ω - a) * (g ω - b)) =
        p ω * (f ω * g ω) - b * (p ω * f ω) - a * (p ω * g ω) + p ω * (a * b) := by
      intro ω; ring
    rw [Finset.sum_congr rfl (fun ω _ => this ω), Finset.sum_add_distrib, Finset.sum_sub_distrib,
      Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hp]
  rw [h]; ring

/-- Bilinear expansion `Var(c f + d g) = c² Var f + d² Var g + 2 c d Cov(f,g)`. -/
theorem variance_lin (p f g : Ω → ℝ) (c d : ℝ) :
    variance p (fun ω => c * f ω + d * g ω) =
      c ^ 2 * variance p f + d ^ 2 * variance p g + 2 * c * d * covariance p f g := by
  unfold variance covariance
  rw [expect_lin p f g c d]
  unfold expect
  have : ∀ ω, p ω * ((c * f ω + d * g ω - (c * ∑ ω, p ω * f ω + d * ∑ ω, p ω * g ω)) *
        (c * f ω + d * g ω - (c * ∑ ω, p ω * f ω + d * ∑ ω, p ω * g ω))) =
      c ^ 2 * (p ω * ((f ω - ∑ ω, p ω * f ω) * (f ω - ∑ ω, p ω * f ω))) +
      d ^ 2 * (p ω * ((g ω - ∑ ω, p ω * g ω) * (g ω - ∑ ω, p ω * g ω))) +
      2 * c * d * (p ω * ((f ω - ∑ ω, p ω * f ω) * (g ω - ∑ ω, p ω * g ω))) := by
    intro ω; ring
  rw [Finset.sum_congr rfl (fun ω _ => this ω), Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]

lemma variance_const (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (c : ℝ) :
    variance p (fun _ => c) = 0 := by
  unfold variance covariance
  rw [expect_const p hp1 c]
  simp [expect]

lemma variance_nonneg (p f : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) : 0 ≤ variance p f := by
  unfold variance covariance expect
  exact Finset.sum_nonneg (fun ω _ => mul_nonneg (hp ω) (mul_self_nonneg _))

/-- `Var(X - Y) = Var X + Var Y - 2 Cov(X, Y)` for any weights. -/
theorem variance_sub (p f g : Ω → ℝ) :
    variance p (fun ω => f ω - g ω) = variance p f + variance p g - 2 * covariance p f g := by
  have h := variance_lin p f g 1 (-1)
  simp only [one_mul, neg_one_mul, ← sub_eq_add_neg] at h
  rw [h]; ring

/-- Common random numbers: coupling `X`, `Y` on the same sample point lowers the variance of the
difference below the independent-coupling value `Var X + Var Y` iff `Cov(X,Y) > 0`. -/
theorem crn_variance_lt_iff (p f g : Ω → ℝ) :
    variance p (fun ω => f ω - g ω) < variance p f + variance p g ↔ 0 < covariance p f g := by
  rw [variance_sub]; constructor <;> intro h <;> linarith

/-- Cauchy-Schwarz for the weighted covariance (needs `p ≥ 0`): `Cov(f,g)² ≤ Var f · Var g`. -/
theorem cov_sq_le (p f g : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) :
    covariance p f g ^ 2 ≤ variance p f * variance p g := by
  unfold variance covariance expect
  set a := ∑ ω, p ω * f ω
  set b := ∑ ω, p ω * g ω
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun ω => Real.sqrt (p ω) * (f ω - a)) (fun ω => Real.sqrt (p ω) * (g ω - b))
  have e1 : ∀ ω, Real.sqrt (p ω) * (f ω - a) * (Real.sqrt (p ω) * (g ω - b)) =
      p ω * ((f ω - a) * (g ω - b)) := by
    intro ω
    have := Real.mul_self_sqrt (hp ω)
    calc _ = (Real.sqrt (p ω) * Real.sqrt (p ω)) * ((f ω - a) * (g ω - b)) := by ring
      _ = _ := by rw [this]
  have e2 : ∀ (u : Ω → ℝ) (c : ℝ), ∀ ω, (Real.sqrt (p ω) * (u ω - c)) ^ 2 =
      p ω * ((u ω - c) * (u ω - c)) := by
    intro u c ω
    rw [mul_pow, Real.sq_sqrt (hp ω)]; ring
  simp only [e1, e2] at h
  exact h

/-- Attaining cases of Cauchy-Schwarz: `Y = X` gives `Cov = Var X`, `Y = -X` gives `-Var X`. -/
theorem cov_self_neg (p f : Ω → ℝ) :
    covariance p f f = variance p f ∧
    covariance p f (fun ω => -f ω) = -variance p f := by
  refine ⟨rfl, ?_⟩
  unfold variance covariance expect
  have : ∀ ω, p ω * ((f ω - ∑ ω, p ω * f ω) * (-f ω - ∑ ω, p ω * -f ω)) =
      -(p ω * ((f ω - ∑ ω, p ω * f ω) * (f ω - ∑ ω, p ω * f ω))) := by
    intro ω
    have h2 : (∑ ω, p ω * -f ω) = -∑ ω, p ω * f ω := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl (fun ω _ => by ring)
    rw [h2]; ring
  rw [Finset.sum_congr rfl (fun ω _ => this ω), Finset.sum_neg_distrib]

/-- Variance of the paired difference in terms of the correlation coefficient: if
`ρ σX σY = Cov(X,Y)` then `Var(X-Y) = σX² + σY² - 2ρσXσY` where `σX² = Var X`, `σY² = Var Y`. -/
theorem variance_sub_corr (p f g : Ω → ℝ) (sx sy rho : ℝ)
    (hx : sx ^ 2 = variance p f) (hy : sy ^ 2 = variance p g)
    (hc : rho * sx * sy = covariance p f g) :
    variance p (fun ω => f ω - g ω) = sx ^ 2 + sy ^ 2 - 2 * rho * sx * sy := by
  rw [variance_sub, ← hx, ← hy]; linarith

/-! ### Antithetic variates (Chebyshev association) -/

/-- Weighted Chebyshev sum inequality in covariance form: a monotone and an antitone function on a
linearly ordered finite probability space are non-positively correlated. -/
theorem cov_nonpos_of_monotone_antitone [LinearOrder Ω] (p f g : Ω → ℝ)
    (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) (hf : Monotone f) (hg : Antitone g) :
    covariance p f g ≤ 0 := by
  have key : ∑ i, ∑ j, p i * p j * ((f i - f j) * (g i - g j)) =
      2 * (expect p (fun ω => f ω * g ω) - expect p f * expect p g) := by
    unfold expect
    have h : ∀ i j, p i * p j * ((f i - f j) * (g i - g j)) =
        (p i * (f i * g i)) * p j - (p i * f i) * (p j * g j) - (p j * f j) * (p i * g i)
          + p i * (p j * (f j * g j)) := by
      intro i j; ring
    simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, hp1]
    ring
  have hnn : ∀ i j, p i * p j * ((f i - f j) * (g i - g j)) ≤ 0 := by
    intro i j
    have hpp : 0 ≤ p i * p j := mul_nonneg (hp i) (hp j)
    apply mul_nonpos_of_nonneg_of_nonpos hpp
    rcases le_total i j with h | h
    · exact mul_nonpos_of_nonpos_of_nonneg (by linarith [hf h]) (by linarith [hg h])
    · exact mul_nonpos_of_nonneg_of_nonpos (by linarith [hf h]) (by linarith [hg h])
  have hs : ∑ i, ∑ j, p i * p j * ((f i - f j) * (g i - g j)) ≤ 0 :=
    Finset.sum_nonpos (fun i _ => Finset.sum_nonpos (fun j _ => hnn i j))
  rw [covariance_eq p f g hp1]
  linarith

section Antithetic

variable [LinearOrder Ω] (p : Ω → ℝ) (σ : Ω → Ω)

omit [LinearOrder Ω] in
lemma expect_comp (hσ : Function.Involutive σ) (hpσ : ∀ ω, p (σ ω) = p ω) (h : Ω → ℝ) :
    expect p (fun ω => h (σ ω)) = expect p h := by
  unfold expect
  have := Equiv.sum_comp (hσ.toPerm σ) (fun ω => p ω * h ω)
  simpa [Function.Involutive.coe_toPerm, hpσ] using this

omit [LinearOrder Ω] in
lemma variance_comp (hσ : Function.Involutive σ) (hpσ : ∀ ω, p (σ ω) = p ω) (f : Ω → ℝ) :
    variance p (fun ω => f (σ ω)) = variance p f := by
  unfold variance covariance
  rw [expect_comp p σ hσ hpσ f]
  exact expect_comp p σ hσ hpσ (fun ω => (f ω - expect p f) * (f ω - expect p f))

/-- **Antithetic variates.** Let `(Ω, p)` be a finite probability space with a linear order, and
`σ` an order-reversing involution preserving `p`. For every monotone `f`,
`Var((f + f∘σ)/2) = (Var f + Cov(f, f∘σ))/2 ≤ Var f / 2`, where `Var f / 2` is the variance of the
mean of two independent draws. -/
theorem antithetic_variance_le (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1)
    (hσ : Function.Involutive σ) (hpσ : ∀ ω, p (σ ω) = p ω) (hσa : Antitone σ)
    (f : Ω → ℝ) (hf : Monotone f) :
    variance p (fun ω => (f ω + f (σ ω)) / 2) =
        (variance p f + covariance p f (fun ω => f (σ ω))) / 2 ∧
      covariance p f (fun ω => f (σ ω)) ≤ 0 ∧
      variance p (fun ω => (f ω + f (σ ω)) / 2) ≤ variance p f / 2 := by
  have hanti : Antitone (fun ω => f (σ ω)) := fun a b hab => hf (hσa hab)
  have hc := cov_nonpos_of_monotone_antitone p f (fun ω => f (σ ω)) hp hp1 hf hanti
  have hlin := variance_lin p f (fun ω => f (σ ω)) (1 / 2) (1 / 2)
  have hv := variance_comp p σ hσ hpσ f
  have e : variance p (fun ω => (f ω + f (σ ω)) / 2) =
      variance p (fun ω => 1 / 2 * f ω + 1 / 2 * f (σ ω)) := by
    congr 1; ext ω; ring
  have hmain : variance p (fun ω => (f ω + f (σ ω)) / 2) =
      (variance p f + covariance p f (fun ω => f (σ ω))) / 2 := by
    rw [e, hlin, hv]; ring
  exact ⟨hmain, hc, by rw [hmain]; linarith⟩

/-- If `f(ω) + f(σ ω)` is constant (e.g. `f` affine under a reflection), the antithetic pair mean
has variance `0`: the antithetic reduction is total. -/
theorem antithetic_zero_variance (hp1 : ∑ ω, p ω = 1) (f : Ω → ℝ) (c : ℝ)
    (h : ∀ ω, f ω + f (σ ω) = c) :
    variance p (fun ω => (f ω + f (σ ω)) / 2) = 0 := by
  have : (fun ω => (f ω + f (σ ω)) / 2) = fun _ => c / 2 := by ext ω; rw [h]
  rw [this]
  exact variance_const p hp1 (c / 2)

end Antithetic

/-- Strict instance: on `Fin 3` with uniform weights, `f = (0,1,2)` and `σ = (2,1,0)`, the
antithetic mean has variance `0 < 1/3 = Var f / 2`. -/
theorem antithetic_strict_example :
    let p : Fin 3 → ℝ := fun _ => 1 / 3
    let f : Fin 3 → ℝ := ![0, 1, 2]
    let σ : Fin 3 → Fin 3 := ![2, 1, 0]
    variance p (fun ω => (f ω + f (σ ω)) / 2) = 0 ∧ variance p f / 2 = 1 / 3 := by
  intro p f σ
  constructor
  · apply antithetic_zero_variance p σ (by norm_num [p, Fin.sum_univ_three]) f 2
    intro ω; fin_cases ω <;> simp [f, σ] <;> norm_num
  · simp [variance, covariance, expect, f, p, Fin.sum_univ_three]
    norm_num

/-- Without monotonicity antithetic coupling can hurt: on `Fin 3` (uniform) with the
reflection `σ = (2,1,0)` and `f = (0,1,0)`, `Var((f + f∘σ)/2) = 2/9 > 1/9 = Var f / 2`. -/
theorem antithetic_can_hurt :
    let p : Fin 3 → ℝ := fun _ => 1 / 3
    let f : Fin 3 → ℝ := ![0, 1, 0]
    let σ : Fin 3 → Fin 3 := ![2, 1, 0]
    variance p f / 2 < variance p (fun ω => (f ω + f (σ ω)) / 2) := by
  intro p f σ
  have e : (fun ω => (f ω + f (σ ω)) / 2) = f := by
    ext ω; fin_cases ω <;> simp [f, σ]
  rw [e]
  have hv : variance p f = 2 / 9 := by
    simp [variance, covariance, expect, f, p, Fin.sum_univ_three]
    norm_num
  rw [hv]; norm_num

/-- Mirrored-seat cancellation: if the seat swap `σ` fixes the symmetric part `h` and negates the
seat-bias term `e`, then the pair mean of `h + b e` equals `h` pointwise, for every bias `b`. -/
theorem seat_swap_cancels_bias (σ : Ω → Ω) (h e : Ω → ℝ) (b : ℝ)
    (hh : ∀ ω, h (σ ω) = h ω) (he : ∀ ω, e (σ ω) = -e ω) (ω : Ω) :
    ((h ω + b * e ω) + (h (σ ω) + b * e (σ ω))) / 2 = h ω := by
  rw [hh, he]; ring

/-! ### Stratification and the law of total variance -/

section Strata

variable {ι : Type*} [Fintype ι] [DecidableEq ι] (p : Ω → ℝ) (s : Ω → ι) (f : Ω → ℝ)

/-- Stratum probability `w_i = P(s = i)`. -/
def stratWeight (i : ι) : ℝ := ∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω

/-- Conditional mean `E[f | s = i]` (`0` for an empty-weight stratum). -/
noncomputable def stratMean (i : ι) : ℝ :=
  (∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω * f ω) / stratWeight p s i

/-- Conditional variance `Var[f | s = i]` (`0` for an empty-weight stratum). -/
noncomputable def stratVar (i : ι) : ℝ :=
  (∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω * (f ω - stratMean p s f i) ^ 2) /
    stratWeight p s i

lemma fiber_decomp (hp : ∀ ω, 0 ≤ p ω) (μ : ℝ) (i : ι) :
    ∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω * (f ω - μ) ^ 2 =
      stratWeight p s i * stratVar p s f i +
        stratWeight p s i * (stratMean p s f i - μ) ^ 2 := by
  by_cases hw : stratWeight p s i = 0
  · have h0 : ∀ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun ω _ => hp ω)).mp hw
    rw [hw]
    simp only [zero_mul, add_zero]
    exact Finset.sum_eq_zero (fun ω hω => by rw [h0 ω hω]; ring)
  · set m := stratMean p s f i with hm
    have hS : ∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω * f ω = m * stratWeight p s i := by
      rw [hm]; unfold stratMean; field_simp
    have hV : stratWeight p s i * stratVar p s f i =
        ∑ ω ∈ Finset.univ.filter (fun ω => s ω = i), p ω * (f ω - m) ^ 2 := by
      unfold stratVar; rw [← hm]; field_simp
    rw [hV]
    have hpt : ∀ ω, p ω * (f ω - μ) ^ 2 =
        p ω * (f ω - m) ^ 2 + 2 * (m - μ) * (p ω * f ω) - 2 * (m - μ) * m * p ω +
          (m - μ) ^ 2 * p ω := by
      intro ω; ring
    rw [Finset.sum_congr rfl (fun ω _ => hpt ω), Finset.sum_add_distrib, Finset.sum_sub_distrib,
      Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, hS]
    unfold stratWeight at *
    ring

/-- **Law of total variance** for the partition `s` (needs `p ≥ 0`):
`Var f = ∑_i w_i Var[f | s=i] + ∑_i w_i (E[f | s=i] - E f)²`. -/
theorem total_variance_decomposition (hp : ∀ ω, 0 ≤ p ω) :
    variance p f = (∑ i, stratWeight p s i * stratVar p s f i) +
      ∑ i, stratWeight p s i * (stratMean p s f i - expect p f) ^ 2 := by
  have h1 : variance p f = ∑ ω, p ω * (f ω - expect p f) ^ 2 := by
    unfold variance covariance expect
    exact Finset.sum_congr rfl (fun ω _ => by ring)
  rw [h1, ← Finset.sum_fiberwise Finset.univ s (fun ω => p ω * (f ω - expect p f) ^ 2)]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  have := fiber_decomp p s f hp (expect p f) i
  simpa using this

/-- Proportional stratification never increases the per-draw variance:
`∑ w_i Var[f|s=i] ≤ Var f`. -/
theorem stratified_within_le (hp : ∀ ω, 0 ≤ p ω) :
    (∑ i, stratWeight p s i * stratVar p s f i) ≤ variance p f := by
  rw [total_variance_decomposition p s f hp]
  have : 0 ≤ ∑ i, stratWeight p s i * (stratMean p s f i - expect p f) ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg
      (Finset.sum_nonneg (fun ω _ => hp ω)) (sq_nonneg _))
  linarith

/-- Equality case: the reduction is zero iff every stratum of positive weight has mean `E f`. -/
theorem stratified_within_eq_iff (hp : ∀ ω, 0 ≤ p ω) :
    (∑ i, stratWeight p s i * stratVar p s f i) = variance p f ↔
      ∀ i, stratWeight p s i ≠ 0 → stratMean p s f i = expect p f := by
  rw [total_variance_decomposition p s f hp]
  have hw : ∀ i, 0 ≤ stratWeight p s i := fun i => Finset.sum_nonneg (fun ω _ => hp ω)
  have hnn : ∀ i ∈ Finset.univ, 0 ≤ stratWeight p s i * (stratMean p s f i - expect p f) ^ 2 :=
    fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  constructor
  · intro h i hi
    have h0 : ∑ i, stratWeight p s i * (stratMean p s f i - expect p f) ^ 2 = 0 := by linarith
    have := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h0 i (Finset.mem_univ i)
    rcases mul_eq_zero.mp this with h' | h'
    · exact absurd h' hi
    · exact sub_eq_zero.mp (pow_eq_zero_iff (two_ne_zero) |>.mp h')
  · intro h
    have : ∑ i, stratWeight p s i * (stratMean p s f i - expect p f) ^ 2 = 0 :=
      Finset.sum_eq_zero (fun i _ => by
        by_cases hi : stratWeight p s i = 0
        · rw [hi]; ring
        · rw [h i hi]; ring)
    linarith

end Strata

end Finite

end Formal.Stats.CRNVariance
