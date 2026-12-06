import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import Formal.Stats.CRNVariance

/-!
# Exact ridge risk, Mallows `C_p`, effective degrees of freedom, and scaling-law elementary facts

Module `Formal.Stats.NoiseScaling`, Lean 4.34.1 / Mathlib. It imports `Formal.Stats.CRNVariance`
for the finite-probability `expect`.

Genuine content (finite probability space; noise coordinates with mean `0` and variance `σ²`):
* `smoother_risk`, `smoother_rss`, `mallows_cp_unbiased`, `mallows_cp_projection`: exact
  bias-variance risk and expected RSS of a diagonal linear smoother, and Mallows' `C_p`
  unbiasedness (so the expectation of the RSS is derived, not assumed);
* ridge in singular coordinates: `ridge_coord_risk_closed`, `ridge_coord_lt_ols_iff`
  (exact per-coordinate ridge-vs-OLS criterion in Hoerl-Kennard canonical form), `ridge_beats_ols`, `ridge_coord_not_lt_ols`,
  `ridge_variance_bias_monotone`, `ridge_insample_risk`, `ridge_df_monotone`;
* `chinchilla_amgm_opt` with attainment `chinchilla_amgm_attained`.
Elementary remnants: `three_axis_err_floor`, `noise_overfit_regime` (monotonicity of an assumed
parametric form).
-/

namespace Formal.Stats.NoiseScaling

open scoped BigOperators

/-- Elementary: monotonicity of the assumed parametric form (Hoffmann et al. 2022 style; the form
is a modelling assumption, not derived). Three-axis scaling risk floor:
For irreducible risk `E0 ≥ 0`, positive data and parameter scaling terms
`A N^(-α)`, `B P^(-β)`, and positive noise-overfitting term `σ^2 df / N`, total
risk strictly exceeds `E0 + σ^2 df / N` and strictly decreases as `P` increases. -/
theorem three_axis_err_floor (E0 A B N P1 P2 alpha beta sig df : ℝ)
    (hA : 0 < A) (hB : 0 < B) (hN : 0 < N)
    (hP1 : 0 < P1) (hP12 : P1 < P2) (hbeta : 0 < beta)
    (hsig : 0 < sig) (hdf : 0 < df) :
    let L := fun P => E0 + A * N ^ (-alpha) + B * P ^ (-beta) + sig ^ 2 * df / N
    (E0 + sig ^ 2 * df / N < L P1) ∧
    (L P2 < L P1) := by
  dsimp only
  have h1 : 0 < A * N ^ (-alpha) := mul_pos hA (Real.rpow_pos_of_pos hN _)
  have h2 : 0 < B * P1 ^ (-beta) := mul_pos hB (Real.rpow_pos_of_pos hP1 _)
  have hP2 : 0 < P2 := lt_trans hP1 hP12
  have hpow : P2 ^ (-beta) < P1 ^ (-beta) := by
    rw [Real.rpow_neg (le_of_lt hP2), Real.rpow_neg (le_of_lt hP1)]
    exact (inv_lt_inv₀ (Real.rpow_pos_of_pos hP2 beta) (Real.rpow_pos_of_pos hP1 beta)).mpr
      (Real.rpow_lt_rpow (le_of_lt hP1) hP12 hbeta)
  have hdec : B * P2 ^ (-beta) < B * P1 ^ (-beta) := mul_lt_mul_of_pos_left hpow hB
  have hnoise : 0 < sig ^ 2 * df / N := by positivity
  exact ⟨by linarith, by linarith⟩

/-- Ridge effective degrees of freedom monotonicity and rank cap:
For singular values `s : ι → ℝ` and ridge penalties `0 < λ₁ < λ₂`,
`df(λ) = ∑ i, s_i^2 / (s_i^2 + λ)` satisfies `0 ≤ df(λ₁) ≤ |ι|` and
`df(λ₂) ≤ df(λ₁)`, with strict decrease whenever some `s i ≠ 0`. -/
theorem ridge_df_monotone {ι : Type*} [Fintype ι] (s : ι → ℝ) (lam1 lam2 : ℝ)
    (hl1 : 0 < lam1) (h12 : lam1 < lam2) :
    let df := fun lam => ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam)
    (0 ≤ df lam1 ∧ df lam1 ≤ (Fintype.card ι : ℝ)) ∧
    (df lam2 ≤ df lam1) ∧
    ((∃ i, s i ≠ 0) → df lam2 < df lam1) := by
  dsimp only
  have hl2 : 0 < lam2 := lt_trans hl1 h12
  have hnn : 0 ≤ ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) := by
    apply Finset.sum_nonneg
    intro i _
    exact div_nonneg (sq_nonneg _) (by nlinarith [sq_nonneg (s i)])
  have hcap : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) ≤ (Fintype.card ι : ℝ) := by
    have hsum : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) ≤ ∑ _i : ι, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro i _
      have hd : 0 < s i ^ 2 + lam1 := by nlinarith [sq_nonneg (s i)]
      rw [div_le_one hd]
      linarith
    simpa using hsum
  have hterm_le : ∀ i : ι, s i ^ 2 / (s i ^ 2 + lam2) ≤ s i ^ 2 / (s i ^ 2 + lam1) := by
    intro i
    have hd1 : 0 < s i ^ 2 + lam1 := by nlinarith [sq_nonneg (s i)]
    exact div_le_div_of_nonneg_left (sq_nonneg (s i)) hd1 (by linarith)
  have hle : ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam2) ≤ ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) :=
    Finset.sum_le_sum (fun i _ => hterm_le i)
  have hstrict : (∃ i, s i ≠ 0) →
      ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam2) < ∑ i : ι, s i ^ 2 / (s i ^ 2 + lam1) := by
    rintro ⟨i0, hi0⟩
    apply Finset.sum_lt_sum (fun i _ => hterm_le i)
    refine ⟨i0, Finset.mem_univ i0, ?_⟩
    have hd1 : 0 < s i0 ^ 2 + lam1 := by nlinarith [sq_nonneg (s i0)]
    exact div_lt_div_of_pos_left (sq_pos_of_ne_zero hi0) hd1 (by linarith)
  exact ⟨⟨hnn, hcap⟩, hle, hstrict⟩

/-- Elementary AM-GM (the lower bound; attainment is `chinchilla_amgm_attained`).
Compute-optimal symmetric power-law allocation:
Under fixed compute `6 N P = C` (`A, B, C, N, P, α > 0`), symmetric scaling
loss `A N^(-α) + B P^(-α)` obeys the AM-GM lower floor
`2 √(A B) (C / 6)^(-α / 2) ≤ A N^(-α) + B P^(-α)`. -/
theorem chinchilla_amgm_opt (A B C N P alpha : ℝ)
    (hA : 0 < A) (hB : 0 < B) (hC : 0 < C) (hN : 0 < N) (hP : 0 < P)
    (hcomp : 6 * N * P = C) :
    2 * Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2)) ≤ A * N ^ (-alpha) + B * P ^ (-alpha) := by
  have hx : 0 < A * N ^ (-alpha) := mul_pos hA (Real.rpow_pos_of_pos hN _)
  have hy : 0 < B * P ^ (-alpha) := mul_pos hB (Real.rpow_pos_of_pos hP _)
  have hNP : N * P = C / 6 := by linarith
  have hC6 : 0 < C / 6 := by linarith
  have hprod : (A * N ^ (-alpha)) * (B * P ^ (-alpha)) =
      (Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2))) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity),
        ← Real.rpow_natCast ((C / 6) ^ (-(alpha / 2))) 2,
        ← Real.rpow_mul (le_of_lt hC6)]
    have hexp : -(alpha / 2) * (2 : ℕ) = -alpha := by push_cast; ring
    rw [hexp, ← hNP, Real.mul_rpow (le_of_lt hN) (le_of_lt hP)]
    ring
  have hnn : 0 ≤ Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2)) := by positivity
  have hamgm : 2 * Real.sqrt ((A * N ^ (-alpha)) * (B * P ^ (-alpha))) ≤
      A * N ^ (-alpha) + B * P ^ (-alpha) := by
    have hsq : 0 ≤ (Real.sqrt (A * N ^ (-alpha)) - Real.sqrt (B * P ^ (-alpha))) ^ 2 := sq_nonneg _
    have hmul := Real.sqrt_mul (le_of_lt hx) (B * P ^ (-alpha))
    rw [sub_sq, Real.sq_sqrt (le_of_lt hx), Real.sq_sqrt (le_of_lt hy)] at hsq
    nlinarith [hmul]
  rw [hprod, Real.sqrt_sq hnn] at hamgm
  linarith

/-- **Attainment for the AM-GM floor**: for `α > 0` the bound of `chinchilla_amgm_opt` is attained
at `N = T^(1/α)` with `T = √(A/B) (C/6)^(α/2)` and `P = (C/6)/N`, so the constant
`2 √(A B) (C/6)^(-α/2)` is the exact minimum of `A N^(-α) + B P^(-α)` on `6 N P = C`. -/
theorem chinchilla_amgm_attained (A B C alpha : ℝ) (hA : 0 < A) (hB : 0 < B) (hC : 0 < C)
    (ha : 0 < alpha) :
    ∃ N P : ℝ, 0 < N ∧ 0 < P ∧ 6 * N * P = C ∧
      A * N ^ (-alpha) + B * P ^ (-alpha) =
        2 * Real.sqrt (A * B) * (C / 6) ^ (-(alpha / 2)) := by
  set K : ℝ := C / 6 with hK
  have hKp : 0 < K := by positivity
  set r : ℝ := K ^ (alpha / 2) with hr
  have hrp : 0 < r := Real.rpow_pos_of_pos hKp _
  set a : ℝ := Real.sqrt A with ha'
  set b : ℝ := Real.sqrt B with hb'
  have hap : 0 < a := Real.sqrt_pos.mpr hA
  have hbp : 0 < b := Real.sqrt_pos.mpr hB
  have hA2 : A = a ^ 2 := (Real.sq_sqrt hA.le).symm
  have hB2 : B = b ^ 2 := (Real.sq_sqrt hB.le).symm
  have hab : Real.sqrt (A * B) = a * b := Real.sqrt_mul hA.le B
  set T : ℝ := a / b * r with hT
  have hTp : 0 < T := by positivity
  set N : ℝ := T ^ alpha⁻¹ with hN
  have hNp : 0 < N := Real.rpow_pos_of_pos hTp _
  have hNa : N ^ alpha = T := by
    rw [hN]; exact Real.rpow_inv_rpow hTp.le ha.ne'
  have hKr : K ^ alpha = r ^ 2 := by
    rw [hr, ← Real.rpow_natCast, ← Real.rpow_mul hKp.le]; congr 1; push_cast; ring
  have hKm : K ^ (-(alpha / 2)) = r⁻¹ := by rw [Real.rpow_neg hKp.le, hr]
  refine ⟨N, K / N, hNp, by positivity, ?_, ?_⟩
  · field_simp; rw [hK]; ring
  · have h1 : N ^ (-alpha) = T⁻¹ := by rw [Real.rpow_neg hNp.le, hNa]
    have h2 : (K / N) ^ (-alpha) = N ^ alpha / K ^ alpha := by
      rw [Real.rpow_neg (by positivity), Real.div_rpow hKp.le hNp.le, inv_div]
    rw [h1, h2, hNa, hKr, hKm, hab, hT, hA2, hB2]
    field_simp
    ring

/-- Elementary: in the assumed form `E0 + B2 + σ² df / N` the excess is linear in `df`.
Noise-dominated capacity overfitting:
At fixed sample size `N > 0` and noise variance `σ^2 > 0`, increasing effective
degrees of freedom `df1 < df2` without bias reduction strictly raises risk by
`σ^2 (df2 - df1) / N > 0`. -/
theorem noise_overfit_regime (E0 B2 N sig df1 df2 : ℝ)
    (hN : 0 < N) (hsig : 0 < sig) (h12 : df1 < df2) :
    let R := fun df => E0 + B2 + sig ^ 2 * df / N
    (R df1 < R df2) ∧
    (R df2 - R df1 = sig ^ 2 * (df2 - df1) / N) := by
  dsimp only
  have hs2 : 0 < sig ^ 2 := sq_pos_of_pos hsig
  have hdiff : (E0 + B2 + sig ^ 2 * df2 / N) - (E0 + B2 + sig ^ 2 * df1 / N) =
      sig ^ 2 * (df2 - df1) / N := by ring
  have hpos : 0 < sig ^ 2 * (df2 - df1) / N := div_pos (mul_pos hs2 (by linarith)) hN
  exact ⟨by linarith, hdiff⟩

/-! ### Exact in-sample risk of diagonal linear smoothers (ridge), Mallows' `C_p` -/

section Smoother

open Formal.Stats.CRNVariance

variable {Ω ι : Type*} [Fintype Ω] [Fintype ι]

lemma expect_sum (p : Ω → ℝ) (g : ι → Ω → ℝ) :
    expect p (fun ω => ∑ i, g i ω) = ∑ i, expect p (g i) := by
  unfold expect
  simp_rw [Finset.mul_sum]
  exact Finset.sum_comm

/-- `E[a ε² + b ε + c] = a σ² + c` when `E ε = 0`, `E ε² = σ²`, `∑ p = 1`. -/
lemma expect_quad (p ε : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (σ2 : ℝ)
    (h1 : expect p ε = 0) (h2 : expect p (fun ω => ε ω ^ 2) = σ2) (a b c : ℝ) :
    expect p (fun ω => a * ε ω ^ 2 + b * ε ω + c) = a * σ2 + c := by
  have e1 := expect_lin p (fun ω => ε ω ^ 2) ε a b
  have e2 := expect_lin p (fun ω => a * ε ω ^ 2 + b * ε ω) (fun _ => (1 : ℝ)) 1 c
  have e3 := expect_const p hp1 1
  have e4 : (fun ω => a * ε ω ^ 2 + b * ε ω + c) =
      fun ω => 1 * (a * ε ω ^ 2 + b * ε ω) + c * 1 := by ext ω; ring
  rw [e4, expect_lin p (fun ω => a * ε ω ^ 2 + b * ε ω) (fun _ => (1 : ℝ)) 1 c, e3, e1, h1, h2]
  ring

/-- Setting for the next results (all labelled as modelling assumptions in `PROOF.md`):
fixed signal coordinates `μ : ι → ℝ`, noise coordinates `ε i : Ω → ℝ` on a finite probability
space `(Ω, p)` with `E ε_i = 0`, `E ε_i² = σ²`, observations `y_i = μ_i + ε_i`, and the diagonal
smoother `ŷ_i = h_i y_i`. The cross-covariances of the noise coordinates are irrelevant. -/
def smootherRisk (p : Ω → ℝ) (h μ : ι → ℝ) (ε : ι → Ω → ℝ) : ℝ :=
  expect p (fun ω => ∑ i, (h i * (μ i + ε i ω) - μ i) ^ 2)

/-- Residual sum of squares `∑ (y_i - ŷ_i)²`, in expectation. -/
def smootherRSS (p : Ω → ℝ) (h μ : ι → ℝ) (ε : ι → Ω → ℝ) : ℝ :=
  expect p (fun ω => ∑ i, ((μ i + ε i ω) - h i * (μ i + ε i ω)) ^ 2)

/-- **Exact in-sample risk (bias-variance) of a diagonal linear smoother**:
`E‖ŷ - μ‖² = σ² ∑ h_i² + ∑ (1 - h_i)² μ_i²`. -/
theorem smoother_risk (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (h μ : ι → ℝ) (ε : ι → Ω → ℝ)
    (σ2 : ℝ) (hm : ∀ i, expect p (ε i) = 0) (hv : ∀ i, expect p (fun ω => ε i ω ^ 2) = σ2) :
    smootherRisk p h μ ε = ∑ i, (σ2 * h i ^ 2 + (1 - h i) ^ 2 * μ i ^ 2) := by
  unfold smootherRisk
  rw [expect_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  have e : (fun ω => (h i * (μ i + ε i ω) - μ i) ^ 2) =
      fun ω => h i ^ 2 * ε i ω ^ 2 + (-2 * h i * (1 - h i) * μ i) * ε i ω + (1 - h i) ^ 2 * μ i ^ 2 := by
    ext ω; ring
  rw [e, expect_quad p (ε i) hp1 σ2 (hm i) (hv i)]
  ring

/-- **Expected residual sum of squares**: `E‖y - ŷ‖² = ∑ (1 - h_i)² (σ² + μ_i²)`. -/
theorem smoother_rss (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (h μ : ι → ℝ) (ε : ι → Ω → ℝ)
    (σ2 : ℝ) (hm : ∀ i, expect p (ε i) = 0) (hv : ∀ i, expect p (fun ω => ε i ω ^ 2) = σ2) :
    smootherRSS p h μ ε = ∑ i, (1 - h i) ^ 2 * (σ2 + μ i ^ 2) := by
  unfold smootherRSS
  rw [expect_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  have e : (fun ω => ((μ i + ε i ω) - h i * (μ i + ε i ω)) ^ 2) =
      fun ω => (1 - h i) ^ 2 * ε i ω ^ 2 + (2 * (1 - h i) ^ 2 * μ i) * ε i ω +
        (1 - h i) ^ 2 * μ i ^ 2 := by
    ext ω; ring
  rw [e, expect_quad p (ε i) hp1 σ2 (hm i) (hv i)]
  ring

/-- **Mallows' `C_p` is unbiased for the in-sample risk** (any diagonal smoother; Mallows 1973,
Efron 2004 for the general covariance-penalty form):
`E[RSS] + 2 σ² tr H - n σ² = E‖ŷ - μ‖²`, with `tr H = ∑ h_i` and `n = |ι|`. -/
theorem mallows_cp_unbiased (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (h μ : ι → ℝ) (ε : ι → Ω → ℝ)
    (σ2 : ℝ) (hm : ∀ i, expect p (ε i) = 0) (hv : ∀ i, expect p (fun ω => ε i ω ^ 2) = σ2) :
    smootherRSS p h μ ε + 2 * σ2 * (∑ i, h i) - (Fintype.card ι : ℝ) * σ2 =
      smootherRisk p h μ ε := by
  rw [smoother_rss p hp1 h μ ε σ2 hm hv, smoother_risk p hp1 h μ ε σ2 hm hv]
  have : (Fintype.card ι : ℝ) * σ2 = ∑ _i : ι, σ2 := by simp
  rw [this, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- For a projection (`h_i ∈ {0,1}`, rank `q = ∑ h_i`) the expected RSS is
`(n - q) σ² + B²` with `B² = ∑ (1 - h_i)² μ_i²` (the squared bias), so
`E[RSS]/σ² - n + 2q = q + B²/σ² ≥ q`, with equality iff `B = 0` (for `σ² > 0`). -/
theorem mallows_cp_projection (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1) (h μ : ι → ℝ) (ε : ι → Ω → ℝ)
    (σ2 : ℝ) (hσ : 0 < σ2) (hm : ∀ i, expect p (ε i) = 0)
    (hv : ∀ i, expect p (fun ω => ε i ω ^ 2) = σ2) (h01 : ∀ i, h i = 0 ∨ h i = 1) :
    let q := ∑ i, h i
    let B2 := ∑ i, (1 - h i) ^ 2 * μ i ^ 2
    smootherRSS p h μ ε = ((Fintype.card ι : ℝ) - q) * σ2 + B2 ∧
    smootherRSS p h μ ε / σ2 - (Fintype.card ι : ℝ) + 2 * q = q + B2 / σ2 ∧
    (q ≤ smootherRSS p h μ ε / σ2 - (Fintype.card ι : ℝ) + 2 * q) ∧
    (smootherRSS p h μ ε / σ2 - (Fintype.card ι : ℝ) + 2 * q = q ↔ B2 = 0) := by
  intro q B2
  have hrss : smootherRSS p h μ ε = ((Fintype.card ι : ℝ) - q) * σ2 + B2 := by
    rw [smoother_rss p hp1 h μ ε σ2 hm hv]
    have hc : ((Fintype.card ι : ℝ) - q) * σ2 = ∑ i, (1 - h i) * σ2 := by
      simp only [q, ← Finset.sum_mul, Finset.sum_sub_distrib]; simp
    rw [hc, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rcases h01 i with h0 | h0 <;> simp [h0]
  have hB : 0 ≤ B2 := Finset.sum_nonneg (fun i _ => mul_nonneg (sq_nonneg _) (sq_nonneg _))
  have hid : smootherRSS p h μ ε / σ2 - (Fintype.card ι : ℝ) + 2 * q = q + B2 / σ2 := by
    rw [hrss]; field_simp; ring
  have hnn : 0 ≤ B2 / σ2 := div_nonneg hB hσ.le
  refine ⟨hrss, hid, by rw [hid]; linarith, ?_⟩
  rw [hid]
  constructor
  · intro h0
    have : B2 / σ2 = 0 := by linarith
    rcases div_eq_zero_iff.mp this with h' | h'
    · exact h'
    · exact absurd h' hσ.ne'
  · intro h0; rw [h0]; simp

end Smoother

/-! ### Ridge regression in singular coordinates -/

section Ridge

open Formal.Stats.CRNVariance

variable {ι : Type*} [Fintype ι]

/-- Ridge shrinkage factor `h_i(λ) = s_i² / (s_i² + λ)` (`X = U diag(s) Vᵀ`; the ridge fit is
`ŷ = U diag(h) Uᵀ y`). -/
noncomputable def ridgeH (s : ι → ℝ) (lam : ℝ) (i : ι) : ℝ := s i ^ 2 / (s i ^ 2 + lam)

/-- Coordinate in-sample risk `σ² h² + (1-h)² (s θ)²` of ridge with parameter `λ`. -/
noncomputable def ridgeCoordRisk (σ2 s θ lam : ℝ) : ℝ :=
  σ2 * (s ^ 2 / (s ^ 2 + lam)) ^ 2 + (1 - s ^ 2 / (s ^ 2 + lam)) ^ 2 * (s * θ) ^ 2

/-- Closed form of the ridge coordinate risk for `λ > 0`:
`(σ² s⁴ + λ² s² θ²) / (s² + λ)²`. -/
theorem ridge_coord_risk_closed (σ2 s θ lam : ℝ) (hl : 0 < lam) :
    ridgeCoordRisk σ2 s θ lam = (σ2 * (s ^ 2) ^ 2 + lam ^ 2 * (s * θ) ^ 2) / (s ^ 2 + lam) ^ 2 := by
  have hd : 0 < s ^ 2 + lam := by positivity
  unfold ridgeCoordRisk
  field_simp
  ring

/-- **Per-coordinate ridge-vs-OLS criterion (in-sample, canonical form; derived here, not stated by Hoerl-Kennard 1970)** (`s ≠ 0`, `λ > 0`): ridge beats
least squares (risk `σ²`) in this coordinate iff `λ (s² θ² - σ²) < 2 σ² s²`. -/
theorem ridge_coord_lt_ols_iff (σ2 s θ lam : ℝ) (hs : s ≠ 0) (hl : 0 < lam) :
    ridgeCoordRisk σ2 s θ lam < ridgeCoordRisk σ2 s θ 0 ↔
      lam * (s ^ 2 * θ ^ 2 - σ2) < 2 * σ2 * s ^ 2 := by
  have hs2 : 0 < s ^ 2 := by positivity
  have hd : 0 < s ^ 2 + lam := by positivity
  have h0 : ridgeCoordRisk σ2 s θ 0 = σ2 := by
    unfold ridgeCoordRisk
    rw [add_zero, div_self hs2.ne']
    ring
  rw [h0, ridge_coord_risk_closed σ2 s θ lam hl, div_lt_iff₀ (by positivity)]
  constructor
  · intro h
    have h' : lam * (lam * (s ^ 2 * θ ^ 2 - σ2) - 2 * σ2 * s ^ 2) < 0 := by nlinarith
    have := (mul_neg_iff.mp h')
    rcases this with ⟨_, h2⟩ | ⟨h1, _⟩
    · linarith
    · linarith
  · intro h
    have h' : lam * (lam * (s ^ 2 * θ ^ 2 - σ2) - 2 * σ2 * s ^ 2) < 0 :=
      mul_neg_of_pos_of_neg hl (by linarith)
    nlinarith

/-- **Ridge improves on least squares** (in-sample analogue of the existence theorem of Hoerl-Kennard 1970, Thm 4.3, with the sufficient condition `λ θ_i² < 2σ²` derived here): if
`σ² > 0`, some `s_i ≠ 0`, and `0 < λ` with `λ θ_i² < 2 σ²` for every `i` with `s_i ≠ 0`, then
the total in-sample ridge risk is strictly below that of least squares (`λ = 0`). -/
theorem ridge_beats_ols {σ2 lam : ℝ} (s θ : ι → ℝ) (hσ : 0 < σ2) (hl : 0 < lam)
    (hne : ∃ i, s i ≠ 0) (hθ : ∀ i, s i ≠ 0 → lam * θ i ^ 2 < 2 * σ2) :
    ∑ i, ridgeCoordRisk σ2 (s i) (θ i) lam < ∑ i, ridgeCoordRisk σ2 (s i) (θ i) 0 := by
  apply Finset.sum_lt_sum
  · intro i _
    by_cases hs : s i = 0
    · simp [ridgeCoordRisk, hs]
    · apply le_of_lt
      rw [ridge_coord_lt_ols_iff σ2 (s i) (θ i) lam hs hl]
      have hs2 : 0 < s i ^ 2 := by positivity
      have h1 : lam * (s i ^ 2 * θ i ^ 2) < 2 * σ2 * s i ^ 2 := by
        have := mul_lt_mul_of_pos_right (hθ i hs) hs2
        nlinarith
      nlinarith [mul_pos hl hσ]
  · obtain ⟨i, hi⟩ := hne
    refine ⟨i, Finset.mem_univ i, ?_⟩
    rw [ridge_coord_lt_ols_iff σ2 (s i) (θ i) lam hi hl]
    have hs2 : 0 < s i ^ 2 := by positivity
    have h1 : lam * (s i ^ 2 * θ i ^ 2) < 2 * σ2 * s i ^ 2 := by
      have := mul_lt_mul_of_pos_right (hθ i hi) hs2
      nlinarith
    nlinarith [mul_pos hl hσ]

/-- **Ridge can lose** (the condition above cannot be dropped): for `s ≠ 0` with `s²θ² > σ²`, and
`λ ≥ 2σ² s² / (s²θ² - σ²)`, the coordinate risk is not below the least-squares risk. -/
theorem ridge_coord_not_lt_ols (σ2 s θ lam : ℝ) (hs : s ≠ 0) (hl : 0 < lam)
    (hbig : lam * (s ^ 2 * θ ^ 2 - σ2) ≥ 2 * σ2 * s ^ 2) :
    ¬ ridgeCoordRisk σ2 s θ lam < ridgeCoordRisk σ2 s θ 0 := by
  rw [ridge_coord_lt_ols_iff σ2 s θ lam hs hl]; exact not_lt.mpr hbig

/-- **Bias-variance monotonicity of ridge** for `0 < λ₁ < λ₂`: the variance term
`σ² ∑ h_i²` is non-increasing (strictly if some `s_i ≠ 0`, `σ² > 0`) and the squared bias
`∑ (1 - h_i)² (s_i θ_i)²` is non-decreasing (strictly if some `s_i θ_i ≠ 0`). -/
theorem ridge_variance_bias_monotone {σ2 lam1 lam2 : ℝ} (s θ : ι → ℝ) (hσ : 0 < σ2)
    (hl1 : 0 < lam1) (h12 : lam1 < lam2) :
    (∑ i, σ2 * ridgeH s lam2 i ^ 2 ≤ ∑ i, σ2 * ridgeH s lam1 i ^ 2) ∧
    ((∃ i, s i ≠ 0) → ∑ i, σ2 * ridgeH s lam2 i ^ 2 < ∑ i, σ2 * ridgeH s lam1 i ^ 2) ∧
    (∑ i, (1 - ridgeH s lam1 i) ^ 2 * (s i * θ i) ^ 2 ≤
      ∑ i, (1 - ridgeH s lam2 i) ^ 2 * (s i * θ i) ^ 2) ∧
    ((∃ i, s i * θ i ≠ 0) → ∑ i, (1 - ridgeH s lam1 i) ^ 2 * (s i * θ i) ^ 2 <
      ∑ i, (1 - ridgeH s lam2 i) ^ 2 * (s i * θ i) ^ 2) := by
  have hl2 : 0 < lam2 := hl1.trans h12
  have hh : ∀ i, 0 ≤ ridgeH s lam2 i ∧ ridgeH s lam2 i ≤ ridgeH s lam1 i := by
    intro i
    unfold ridgeH
    have hd1 : 0 < s i ^ 2 + lam1 := by positivity
    exact ⟨by positivity, div_le_div_of_nonneg_left (sq_nonneg _) hd1 (by linarith)⟩
  have hhs : ∀ i, s i ≠ 0 → ridgeH s lam2 i < ridgeH s lam1 i := by
    intro i hi
    unfold ridgeH
    have hd1 : 0 < s i ^ 2 + lam1 := by positivity
    exact div_lt_div_of_pos_left (by positivity) hd1 (by linarith)
  have one_sub : ∀ i, 1 - ridgeH s lam1 i = lam1 / (s i ^ 2 + lam1) := by
    intro i; unfold ridgeH
    have : 0 < s i ^ 2 + lam1 := by positivity
    field_simp; ring
  have one_sub2 : ∀ i, 1 - ridgeH s lam2 i = lam2 / (s i ^ 2 + lam2) := by
    intro i; unfold ridgeH
    have : 0 < s i ^ 2 + lam2 := by positivity
    field_simp; ring
  have hb : ∀ i, 0 ≤ 1 - ridgeH s lam1 i ∧ 1 - ridgeH s lam1 i ≤ 1 - ridgeH s lam2 i := by
    intro i
    obtain ⟨a, b⟩ := hh i
    have : ridgeH s lam1 i ≤ 1 := by
      unfold ridgeH
      have hd1 : 0 < s i ^ 2 + lam1 := by positivity
      rw [div_le_one hd1]; linarith
    constructor <;> linarith
  have hbs : ∀ i, s i ≠ 0 → 1 - ridgeH s lam1 i < 1 - ridgeH s lam2 i := fun i hi => by
    linarith [hhs i hi]
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply Finset.sum_le_sum; intro i _
    obtain ⟨a, b⟩ := hh i
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ a b 2) hσ.le
  · rintro ⟨i, hi⟩
    apply Finset.sum_lt_sum
    · intro j _
      obtain ⟨a, b⟩ := hh j
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ a b 2) hσ.le
    · refine ⟨i, Finset.mem_univ i, ?_⟩
      obtain ⟨a, b⟩ := hh i
      exact mul_lt_mul_of_pos_left (pow_lt_pow_left₀ (hhs i hi) a (by norm_num)) hσ
  · apply Finset.sum_le_sum; intro i _
    obtain ⟨a, b⟩ := hb i
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ a b 2) (sq_nonneg _)
  · rintro ⟨i, hi⟩
    have hsi : s i ≠ 0 := left_ne_zero_of_mul hi
    apply Finset.sum_lt_sum
    · intro j _
      obtain ⟨a, b⟩ := hb j
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ a b 2) (sq_nonneg _)
    · refine ⟨i, Finset.mem_univ i, ?_⟩
      obtain ⟨a, b⟩ := hb i
      exact mul_lt_mul_of_pos_right (pow_lt_pow_left₀ (hbs i hsi) a (by norm_num))
        (by positivity)

/-- The ridge in-sample risk in the noise model of `smoother_risk` equals the sum of the
coordinate risks `ridgeCoordRisk`. -/
theorem ridge_insample_risk {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (hp1 : ∑ ω, p ω = 1)
    (s θ : ι → ℝ) (lam : ℝ) (ε : ι → Ω → ℝ) (σ2 : ℝ)
    (hm : ∀ i, expect p (ε i) = 0) (hv : ∀ i, expect p (fun ω => ε i ω ^ 2) = σ2) :
    smootherRisk p (ridgeH s lam) (fun i => s i * θ i) ε =
      ∑ i, ridgeCoordRisk σ2 (s i) (θ i) lam := by
  rw [smoother_risk p hp1 _ _ ε σ2 hm hv]
  rfl

end Ridge

end Formal.Stats.NoiseScaling
