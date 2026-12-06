import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic

/-!
# Ledoit-Wolf oracle shrinkage toward a scaled identity, and elementary conditioning facts

Kernel-checked Lean 4 / Mathlib statements.

**Oracle shrinkage (Ledoit and Wolf 2004, Theorem 2.1, restricted to convex combinations).**
On a finite probability space `Ω` with weights `w`, let `S : Ω → d → d → ℝ` be a random square
matrix (an estimator of `Σ`) which is unbiased entrywise, `E[S] = Σ`, and let `μ` be a scalar.
For the Frobenius loss, the expected loss of `ρ μ I + (1 - ρ) S` is
`(1 - ρ)² β² + ρ² α²` with `α² = ‖μ I - Σ‖²` and `β² = E‖S - Σ‖²`, hence is minimised
exactly at `ρ* = β² / (α² + β²)` with minimum `α² β² / (α² + β²)`.
The plug-in (bona fide) Ledoit-Wolf estimator, in which `α²` and `β²` are estimated from data, and
the identification of `S` with the sample covariance matrix are not formalized.

**Elementary conditioning facts.** The condition number after shrinkage of extreme eigenvalues,
the rank of `X Xᵀ` for a `p × n` data matrix, the Marchenko-Pastur edge ratio as an algebraic
function of `√γ`, and a ridge ratio. The Marchenko-Pastur law itself is not formalized.
-/

namespace Formal.Stats.LedoitWolf

open scoped BigOperators

section Oracle

variable {Ω d : Type*} [Fintype Ω] [Fintype d] [DecidableEq d]

/-- The scaled identity target `μ I`. -/
def target (μ : ℝ) : d → d → ℝ := fun i j => if i = j then μ else 0

/-- Expected squared Frobenius loss of `ρ μ I + (1 - ρ) S` as an estimator of `Σ`
under the finite law `w` of the random matrix `S`. -/
def risk (w : Ω → ℝ) (S : Ω → d → d → ℝ) (Sig : d → d → ℝ) (μ ρ : ℝ) : ℝ :=
  ∑ ω, w ω * ∑ i, ∑ j, (ρ * target μ i j + (1 - ρ) * S ω i j - Sig i j) ^ 2

/-- `α² = ‖μ I - Σ‖²_F`. -/
def alphaSq (Sig : d → d → ℝ) (μ : ℝ) : ℝ :=
  ∑ i, ∑ j, (target (d := d) μ i j - Sig i j) ^ 2

/-- `β² = E ‖S - Σ‖²_F`. -/
def betaSq (w : Ω → ℝ) (S : Ω → d → d → ℝ) (Sig : d → d → ℝ) : ℝ :=
  ∑ ω, w ω * ∑ i, ∑ j, (S ω i j - Sig i j) ^ 2

lemma alphaSq_nonneg (Sig : d → d → ℝ) (μ : ℝ) : 0 ≤ alphaSq Sig μ :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

omit [DecidableEq d] in
lemma betaSq_nonneg (w : Ω → ℝ) (S : Ω → d → d → ℝ) (Sig : d → d → ℝ)
    (hw : ∀ ω, 0 ≤ w ω) : 0 ≤ betaSq w S Sig :=
  Finset.sum_nonneg fun ω _ => mul_nonneg (hw ω)
    (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)

lemma weighted_sum_aux (w Q C : Ω → ℝ) (A c1 c2 c3 : ℝ) :
    ∑ ω, w ω * (c1 * A + c2 * Q ω + c3 * C ω) =
      c1 * A * (∑ ω, w ω) + c2 * (∑ ω, w ω * Q ω) + c3 * (∑ ω, w ω * C ω) := by
  have h : ∀ ω, w ω * (c1 * A + c2 * Q ω + c3 * C ω) =
      (c1 * A) * w ω + c2 * (w ω * Q ω) + c3 * (w ω * C ω) := fun ω => by ring
  rw [Finset.sum_congr rfl (fun ω _ => h ω), Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]

/-- **Risk decomposition.** If `Σ_ω w ω = 1` and `S` is entrywise unbiased
(`Σ_ω w ω S ω i j = Σ i j`), then the expected Frobenius loss of `ρ μ I + (1 - ρ) S` is
`(1 - ρ)² β² + ρ² α²`. -/
theorem risk_decomp (w : Ω → ℝ) (S : Ω → d → d → ℝ) (Sig : d → d → ℝ) (μ ρ : ℝ)
    (hw : ∑ ω, w ω = 1) (hunb : ∀ i j, ∑ ω, w ω * S ω i j = Sig i j) :
    risk w S Sig μ ρ = (1 - ρ) ^ 2 * betaSq w S Sig + ρ ^ 2 * alphaSq Sig μ := by
  have pt : ∀ ω i j, (ρ * target μ i j + (1 - ρ) * S ω i j - Sig i j) ^ 2 =
      ρ ^ 2 * (target μ i j - Sig i j) ^ 2 + (1 - ρ) ^ 2 * (S ω i j - Sig i j) ^ 2
        + 2 * ρ * (1 - ρ) * ((target μ i j - Sig i j) * (S ω i j - Sig i j)) := by
    intro ω i j; ring
  have cross : ∑ ω, w ω * ∑ i, ∑ j, ((target μ i j - Sig i j) * (S ω i j - Sig i j)) = 0 := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    have : ∑ ω, w ω * ((target μ i j - Sig i j) * (S ω i j - Sig i j)) =
        (target μ i j - Sig i j) * (∑ ω, w ω * S ω i j) -
          (target μ i j - Sig i j) * Sig i j * ∑ ω, w ω := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ω _ => by ring
    rw [this, hunb, hw]; ring
  have row : ∀ ω, ∑ i, ∑ j, (ρ * target μ i j + (1 - ρ) * S ω i j - Sig i j) ^ 2 =
      ρ ^ 2 * (∑ i, ∑ j, (target (d := d) μ i j - Sig i j) ^ 2) +
      (1 - ρ) ^ 2 * (∑ i, ∑ j, (S ω i j - Sig i j) ^ 2) +
      2 * ρ * (1 - ρ) * (∑ i, ∑ j, ((target μ i j - Sig i j) * (S ω i j - Sig i j))) := by
    intro ω
    simp_rw [pt, Finset.sum_add_distrib, ← Finset.mul_sum]
  unfold risk betaSq alphaSq
  simp_rw [row]
  rw [weighted_sum_aux w]
  rw [cross, hw]; ring

/-- Scalar completing-the-square: for `a, b ≥ 0` with `a + b > 0`,
`(1 - ρ)² b + ρ² a = a b / (a + b) + (a + b) (ρ - b / (a + b))²`. -/
lemma quad_complete (a b ρ : ℝ) (hab : 0 < a + b) :
    (1 - ρ) ^ 2 * b + ρ ^ 2 * a = a * b / (a + b) + (a + b) * (ρ - b / (a + b)) ^ 2 := by
  have hne : a + b ≠ 0 := ne_of_gt hab
  field_simp [hne]
  ring

/-- **Ledoit-Wolf oracle shrinkage intensity** (Ledoit and Wolf 2004, Theorem 2.1, for convex
combinations of `μ I` and an unbiased `S`): if `α² + β² > 0`, then with
`ρ* = β² / (α² + β²) ∈ [0, 1]` and `R* = α² β² / (α² + β²)`,
`risk(ρ) = R* + (α² + β²) (ρ - ρ*)²` for every real `ρ`; consequently `ρ*` minimises the
expected Frobenius loss, it is the unique minimiser, and `R* ≤ min(α², β²)`
(the endpoints `ρ = 0` and `ρ = 1` have risk `β²` and `α²`). -/
theorem lw_oracle_shrinkage (w : Ω → ℝ) (S : Ω → d → d → ℝ) (Sig : d → d → ℝ) (μ : ℝ)
    (hw0 : ∀ ω, 0 ≤ w ω) (hw : ∑ ω, w ω = 1)
    (hunb : ∀ i j, ∑ ω, w ω * S ω i j = Sig i j)
    (hpos : 0 < alphaSq Sig μ + betaSq w S Sig) (ρ : ℝ) :
    let a := alphaSq Sig μ
    let b := betaSq w S Sig
    (0 ≤ b / (a + b) ∧ b / (a + b) ≤ 1) ∧
    (risk w S Sig μ ρ = a * b / (a + b) + (a + b) * (ρ - b / (a + b)) ^ 2) ∧
    (a * b / (a + b) ≤ risk w S Sig μ ρ) ∧
    (risk w S Sig μ ρ = a * b / (a + b) → ρ = b / (a + b)) ∧
    (a * b / (a + b) ≤ a ∧ a * b / (a + b) ≤ b) ∧
    (risk w S Sig μ 0 = b ∧ risk w S Sig μ 1 = a) := by
  intro a b
  have ha : 0 ≤ a := alphaSq_nonneg Sig μ
  have hb : 0 ≤ b := betaSq_nonneg w S Sig hw0
  have hdec := fun ρ' => risk_decomp w S Sig μ ρ' hw hunb
  have hq := quad_complete a b ρ hpos
  have hrisk : risk w S Sig μ ρ = a * b / (a + b) + (a + b) * (ρ - b / (a + b)) ^ 2 := by
    rw [hdec ρ]; exact hq
  have hsq : 0 ≤ (a + b) * (ρ - b / (a + b)) ^ 2 := mul_nonneg hpos.le (sq_nonneg _)
  refine ⟨⟨div_nonneg hb hpos.le, (div_le_one hpos).mpr (by linarith)⟩, hrisk, ?_, ?_, ?_, ?_⟩
  · rw [hrisk]; linarith
  · intro h
    rw [hrisk] at h
    have h0 : (a + b) * (ρ - b / (a + b)) ^ 2 = 0 := by linarith
    have h1 : (ρ - b / (a + b)) ^ 2 = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exact absurd h (ne_of_gt hpos)
      · exact h
    have := pow_eq_zero_iff (two_ne_zero) |>.mp h1
    linarith
  · constructor
    · rw [div_le_iff₀ hpos]; nlinarith
    · rw [div_le_iff₀ hpos]; nlinarith
  · rw [hdec 0, hdec 1]; constructor <;> ring

end Oracle

/-! ### Elementary conditioning facts -/

/-- Strict contraction of the condition number under linear shrinkage of extreme eigenvalues:
for `0 < lmin < lmax`, `lmin ≤ μ`, and `ρ ∈ (0, 1)`,
`((1 - ρ) lmax + ρ μ)/((1 - ρ) lmin + ρ μ) < lmax / lmin`. (Statement about the two numbers;
that these are the extreme eigenvalues of `ρ μ I + (1 - ρ) S` is not formalized.) -/
theorem shrink_cond_contract (lmin lmax mu alpha : ℝ)
    (hmin : 0 < lmin) (hlt : lmin < lmax)
    (hmu_lo : lmin ≤ mu) (_hmu_hi : mu ≤ lmax)
    (ha0 : 0 < alpha) (ha1 : alpha < 1) :
    ((1 - alpha) * lmax + alpha * mu) / ((1 - alpha) * lmin + alpha * mu) <
      lmax / lmin := by
  have hden : 0 < (1 - alpha) * lmin + alpha * mu := by nlinarith
  rw [div_lt_div_iff₀ hden hmin]
  have hmu_pos : 0 < mu := lt_of_lt_of_le hmin hmu_lo
  have hdiff : lmax * ((1 - alpha) * lmin + alpha * mu) -
      ((1 - alpha) * lmax + alpha * mu) * lmin = alpha * mu * (lmax - lmin) := by ring
  have hpos : 0 < alpha * mu * (lmax - lmin) := by
    have : 0 < lmax - lmin := by linarith
    positivity
  linarith

/-- Rank wall: for a `p × n` real data matrix `X`, `rank (X Xᵀ) ≤ n`; hence if `n < p` the
Gram matrix `X Xᵀ` (the uncentred sample covariance up to a scalar) is singular. -/
theorem sample_cov_rank_wall {n p : ℕ} (X : Matrix (Fin p) (Fin n) ℝ) (hlt : n < p) :
    (X * X.transpose).rank ≤ n ∧ (X * X.transpose).rank < p ∧ ¬ IsUnit (X * X.transpose) := by
  have h1 : (X * X.transpose).rank ≤ n :=
    (Matrix.rank_mul_le_left X X.transpose).trans (by simpa using Matrix.rank_le_width X)
  refine ⟨h1, lt_of_le_of_lt h1 hlt, fun hu => ?_⟩
  have h2 := Matrix.rank_of_isUnit (X * X.transpose) hu
  rw [Fintype.card_fin] at h2
  omega

/-- Algebra of the Marchenko-Pastur support edges `(1 ± √γ)²`: for `0 < g1 < g2 < 1`, the ratio
`κ(γ) = ((1 + √γ)/(1 - √γ))²` of the upper to the lower edge exceeds `1`, is strictly increasing
in `γ`, and exceeds `1/(1 - √γ)²`. The Marchenko-Pastur theorem (that these are the limiting
spectrum edges of a sample covariance matrix) is not formalized. -/
theorem mp_edge_ratio_mono (g1 g2 : ℝ)
    (hg1 : 0 < g1) (h12 : g1 < g2) (hg2 : g2 < 1) :
    let kap := fun g => ((1 + Real.sqrt g) / (1 - Real.sqrt g)) ^ 2
    (1 < kap g1) ∧
    (kap g1 < kap g2) ∧
    (1 / (1 - Real.sqrt g1) ^ 2 < kap g1) := by
  dsimp only
  have hs1_pos : 0 < Real.sqrt g1 := Real.sqrt_pos.mpr hg1
  have hs12 : Real.sqrt g1 < Real.sqrt g2 := Real.sqrt_lt_sqrt (le_of_lt hg1) h12
  have hs2_lt1 : Real.sqrt g2 < 1 := by
    calc Real.sqrt g2 < Real.sqrt 1 := Real.sqrt_lt_sqrt (by linarith) hg2
      _ = 1 := Real.sqrt_one
  have hs1_lt1 : Real.sqrt g1 < 1 := lt_trans hs12 hs2_lt1
  have hd1 : 0 < 1 - Real.sqrt g1 := by linarith
  have hd2 : 0 < 1 - Real.sqrt g2 := by linarith
  have hr1 : 1 < (1 + Real.sqrt g1) / (1 - Real.sqrt g1) := (one_lt_div hd1).mpr (by linarith)
  have hr12 : (1 + Real.sqrt g1) / (1 - Real.sqrt g1) <
      (1 + Real.sqrt g2) / (1 - Real.sqrt g2) := by
    rw [div_lt_div_iff₀ hd1 hd2]
    nlinarith
  have hgt1 : 1 < ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 := by nlinarith
  have hinc : ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 <
      ((1 + Real.sqrt g2) / (1 - Real.sqrt g2)) ^ 2 := by nlinarith
  have hfloor : 1 / (1 - Real.sqrt g1) ^ 2 < ((1 + Real.sqrt g1) / (1 - Real.sqrt g1)) ^ 2 := by
    rw [div_pow]
    apply div_lt_div_of_pos_right _ (sq_pos_of_pos hd1)
    nlinarith
  exact ⟨hgt1, hinc, hfloor⟩

/-- Scalar ridge bound: for `Δ ≠ 0`, `λ ≥ 0`, `α > 0`,
`0 < Δ² / (λ + α) ≤ Δ² / α`. (No claim about linear discriminant analysis is formalized.) -/
theorem ridge_ratio_bounds (delta lam alpha : ℝ)
    (hdel : delta ≠ 0) (hlam : 0 ≤ lam) (ha : 0 < alpha) :
    (0 < delta ^ 2 / (lam + alpha)) ∧
    (delta ^ 2 / (lam + alpha) ≤ delta ^ 2 / alpha) := by
  have hd2 : 0 < delta ^ 2 := sq_pos_of_ne_zero hdel
  exact ⟨div_pos hd2 (by linarith),
         div_le_div_of_nonneg_left (le_of_lt hd2) ha (by linarith)⟩

end Formal.Stats.LedoitWolf
